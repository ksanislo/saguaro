# REPORT-ik2-lane-145 - Inkling's CPU lane on the model host (PLAN-ik2-lane-145, MAP-ik2 S2 / M1)

Base `saguaro/q1-int-145-prep` (tip `1fdba0639f`). No card of any kind was used: no GPU test binary, no engine
start, no `nvidia-smi`/`rocm-smi` load. Every build, test and log is under `./scratch/`; relative paths only; no
`cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; nothing pushed; one commit per numbered step.

This report is written step by step as the plan is carried out; each numbered step below is its commit. All five
steps are carried out and committed; the card runs owed are listed at the end.

## Step 1 - how saguaro-ik2 gets its lane speed, and what the host lacks of it

The lane is the offload path's "lane-parity" mode (`SAGUARO_IK2_LANE`): a routed expert the VRAM tier does not
hold is computed on the CPU, in host memory, while the GPU runs the experts it holds - instead of waiting for the
expert's bytes over PCIe (`src/ik2/ik2_cpu.hpp:1-4`'s 18 MB; Mini's NVFP4 expert is 4.48 MB,
`tests/ik2_off_test.cu:347`). Every expert - CPU's or GPU's - runs in `ik2_exact.h`'s fixed-order sums, so the
CPU's rows are the GPU's bits and an answer does not depend on where an expert ran (`src/ik2/ik2_exact.h:1-14`,
`row_dot` at `:312`, `swiglu` at `:162`).

### Which rows go to the CPU

Per visit the GPU's plan kernel splits the token's K picks: a hit (the tier / staging holds it) is fetched and
computed on the GPU; a miss is given to the CPU lane. `off_lane_plan` (`src/ik2/ik2_off.cu`, declared
`src/ik2/ik2_off.cuh:87-90`) writes a `LaneJob` (`ik2_off.cuh:52-59`: `seq`, `layer`, the miss's `slot`/`e`/`sg`/
`su`, and `x [C]` at `kLaneJobX`) into host memory mapped for the lane, and marks the lane's picks `cls` 1 - the
GPU's `off_gate_up_x` / `off_down_x` skip those slots (`ik2_off.cuh:91-97`) - the rest `cls` 0. The token path
runs it at `src/ik2/ik2_main.cu:5795-5806`: `off_lane_plan` -> `off_fetch_copy` (the hits over the bus) ->
`off_gate_up_x` / `off_down_x` (the GPU's rows) -> `off_lane_wait` (the lane's rows into `y`,
`ik2_main.cu:5803`). The lane's `Server` (`src/ik2/ik2_lane.cpp:746`) polls the job's `seq` (`loop`,
`ik2_lane.cpp:869-890`), computes each miss's experts - gate / up rows then the SwiGLU, then the down rows
(`compute`, `ik2_lane.cpp:786-832`) - and writes the rows and its `seq` (`run`, `ik2_lane.cpp:845-867`).

### The split's decision (which miss to the lane, which to the bus)

`LaneCost` (`ik2_off.cuh:70-73`): `cpu[2]`, `fetch[2]`, `gpu[2]` by format (0 NVFP4, 1 Q8_0) and `lat`, the
lane's round trip; `force` 1 = every miss fetched, 2 = every miss on the CPU (tests). `off_lane_plan` weighs,
per miss, the lane's `cpu` time against the bus's `fetch` + the GPU's `gpu`, and takes the split that finishes
first. The figures are measured at the load (`lane_init`, `ik2_main.cu:7844-7913`) or read from the per-PC
calibration file (`lane_calib_read`, `ik2_main.cu:7483`; kept at `:7907-7911`).

### Size trial (the lane's width)

The lane's size is tried in real decode (`SAGUARO_IK2_LANE_TUNE`), not only at the load: a lane is made at its
largest - every logical CPU of the process but one - workers past the size in use asleep (`set_active`,
`ik2_lane.hpp:74-77`), and the trial measures the candidate sizes on the answers' own tokens
(`ik2_main.cu:7508-7999`). The trial's decisions - a block's value, the first round's climb cut, the sizes that
leave, when it is over, which size is kept - are pure in `src/ik2/ik2_lane_tune.hpp` (`ik2::tune`;
`tests/ik2_lane_tune_test.cpp` drives them on synthetic block timings, no GPU, no clock). `lane_tune_token`
runs per decoded token (`ik2_main.cu:7945`); `lane_tune_break` ends a run of measured tokens at a prompt read,
a new request or a drafted window (`ik2_main.cu:8867`, `:10622`, `:16845`, `:17147`). Other programs' CPU use
is read (`lane_tune_cpu`, `ik2_main.cu:7555-7557`) and the lane gives back the CPUs they need beyond the free
ones (`ik2_main.cu:7674`), taking them again when it is quiet. When `SAGUARO_IK2_LANE_THREADS` names the size
(or the calibration file kept one) the load's own timing sizes the lane instead and the decode trial is off
(`ik2_main.cu:7812-7843`, `:7918-7923`).

### Thread split

The lane's workers are `hy4::Lane`'s (`src/hy4/hy4_lane.cpp`): one a physical core (`maya::kernels::cpu::
physical_cores`, `hy4_lane.cpp:112`), pinned a core each, NUMA node by node, with a busy-PC core reserve
(`LaneReserve`, `hy4_lane.hpp:78-96`; `hy4_lane.cpp:400-410`) - a few workers sit the jobs out, asleep, while
other programs keep the PC busy, and every worker works on an idle PC. `Server::compute` cuts each expert's
rows into pieces of `kGuRows = 32` (gate / up) and `kDownRows = 48` (down) (`ik2_lane.cpp:737`) and runs them
on `lane_->parallel_for` (`ik2_lane.cpp:814`, `:826`), so a visit's 2-6 experts spread evenly over a wide lane.
Each worker reads its piece's input from its own copy (`local`, `ik2_lane.cpp:799-813`) - the same values, the
same bits - because the down pieces' input (`h`) was just written from every core, and reading it in place was
several times slower on all workers at once while those lines were still passing between the cores
(`ik2_lane.cpp:790-795`; ~5x a job on two sockets).

### NUMA

On Linux with 2+ nodes the experts' spans are placed on their nodes before anything writes them
(`ik2::lane::place`, `ik2_lane.cpp:664-708`: `MPOL_BIND` where the node's free + page-cache room holds its
share, else `MPOL_PREFERRED`; `MADV_POPULATE_WRITE`, or a write per page where the kernel lacks it; a thread a
core faulting them in). `numa_parts` (`ik2_lane.cpp:642-662`) decides the node count - 1 when one node, not
Linux, `SAGUARO_IK2_LANE_NUMA=0`, or a process kept to part of the CPUs (`taskset` / a container). `Server::
parts_setup` (`ik2_lane.cpp:755-764`) maps each piece's rows to its node's workers (`gu_node_` / `d_node_`) and
`parallel_for` takes each piece first by its rows' node's workers (`node_of`, `ik2_lane.cpp:824`, `:831`). The
caller splits each expert's gate / up / down rows into `parts()`, part q on node q (`ik2_lane.hpp:36-49`).

### Overlap with the card

The lane runs beside the GPU's fetch and compute, not after: `off_lane_plan` posts the job and the GPU's
`off_fetch_copy` copies the hits while the lane polls; `off_gate_up_x` / `off_down_x` run the GPU's rows
(`cls` 0) while the lane runs the misses (`cls` 1); `off_lane_wait` (`ik2_main.cu:5803`) then reads the lane's
rows into `y`. The lane's poll loop spins for 20 ms after the last job - a token's visits come a fraction of a
millisecond apart - then naps 50 / 500 us (`ik2_lane.cpp:881-888`), so a decode's steady stream keeps the
lane's cores busy without a syscall per token. The lane's per-expert time is re-measured as it runs and its
figure re-sent when it moves by more than a tenth (a busy PC) (`ik2_main.cu:7944-7946`; `Server::us_expert`,
`ik2_lane.hpp:78-79`; the round-trip `lat` keeps a small job from making the lane look slower an expert than
it is, `ik2_lane.cpp:860-863`).

### What the host lacks of it

1. **hosted_par's join refuses lane rows.** `src/ik2/ik2_main.cu:19021-19023`: the shared step (`hosted_par`)
   is taken only where `g_host_join && g_off_dynamic && !g_lane && ik2plan::par_join_rows_per_round(...) > 0`.
   The `!g_lane` keeps every lane start off the join path.
2. **The lane is never initialised on the host's mode.** `lane_init` runs only where `!g_off_dynamic`
   (`ik2_main.cu:15435-15438`), but the host serves the experts-in-RAM load with the dynamic GPU cache on
   (`g_off_dynamic`, `ik2_main.cu:13297`; `SAGUARO_IK2_HOST_JOIN`'s join at `:13337-13341`). So on the host
   `g_lane` is false: the lane's mailboxes, calibration and `Server` are never made, and the two conditions
   (`!g_off_dynamic` for the lane, `g_off_dynamic` for the join) are directly contradictory today.
3. **The join path has no lane branch.** `par_launches`' offload branch (`g_off_dynamic`,
   `ik2_main.cu:9278-9300`) plans every row's picks once a layer with `off_cache_plan` and fetches the union
   with `off_fetch_copy` - every miss over the bus; it never posts a `LaneJob`. The token path's lane branch
   (`ik2_main.cu:5795-5806`) has no counterpart here (`g_lane` appears in `par_launches` only as the
   `exp_tc` guard at `:9268`).
4. **serve/families/ik2.py refuses the lane and ignores --threads.** The lane's settings are in `REFUSED_ENV`
   (`serve/families/ik2.py:59-61`: `SAGUARO_IK2_LANE`, `_LANE_THREADS`, `_LANE_ROWS`, `_LANE_NUMA`,
   `_LANE_TUNE`, and `SAGUARO_IK2_CPU`) - `to_host` raises "not served by the model host yet". `--threads` is
   a `HOST_WAY` note (`ik2.py:38`: "the host's path has no CPU lane yet - its threads do nothing there"), so
   it is accepted and dropped. **Today: the lane env is refused, `--threads` is ignored.**

## Step 2 - the family translates the lane's settings and --threads with their old meaning

`4a037c547a` (serve/families/ik2.py, serve/test_ik2_host.py). Step 1's item 4, answered: **today the lane env goes
to the engine as it is, and --threads stays a note.**

### Old lines before/after

- `REFUSED_ENV` (ik2.py:59-61 before): `("SAGUARO_IK2_EP", "SAGUARO_IK2_TP", "SAGUARO_IK2_CPU",
  "SAGUARO_IK2_LANE", "SAGUARO_IK2_LANE_THREADS", "SAGUARO_IK2_LANE_ROWS", "SAGUARO_IK2_LANE_NUMA",
  "SAGUARO_IK2_LANE_TUNE")` - `to_host` raised "not served by the model host yet" on any of the five lane
  settings. After: `REFUSED_ENV = ("SAGUARO_IK2_EP", "SAGUARO_IK2_TP", "SAGUARO_IK2_CPU")` - the two-GPU modes
  and the CPU-only decode path are still refused by name; a new `LANE_ENV` tuple (ik2.py:75-76) carries the five
  lane settings through in the config's "env" (serve/server.py's child_env rides them to the host process), with
  their old meaning - the engine's `lane_init` and its `SAGUARO_IK2_LANE*` getenvs read them exactly as it reads
  them in saguaro-ik2. One note at the start names the ones set (ik2.py:222-227), never a silent pass-through.
- `HOST_WAY["--threads"]` (ik2.py:43 before): "the host's path has no CPU lane yet - its threads do nothing
  there" - accepted and dropped. After (ik2.py:43-48): the note says the host's CPU lane sizes itself (the load's
  timing, the decode's size trial - `SAGUARO_IK2_LANE_TUNE`), that --threads was the engine's own pinned-load /
  CPU-pool count (`src/ik2/ik2_main.cu:14250`, `:12938`) which the host does not run, and that a fixed lane width
  is `SAGUARO_IK2_LANE_THREADS'`, which goes as it is.

### The tricks, and where they went

- **--threads is never the lane's width.** Naming it as the width would fix that width and drop the trial (the
  plan's mark is saguaro-ik2's speed, which the trial serves); the width names itself - `SAGUARO_IK2_LANE_THREADS'`
  or the trial's. The note says so (ik2.py:226-227).
- **The width names itself, 0 included** (`SAGUARO_IK2_LANE_THREADS=0` goes as it is - the lane's smallest size;
  the test pins it, test_ik2_host.py:272-274).
- **Refused stays refused, by name**: `SAGUARO_IK2_EP` / `_TP` / `_CPU` still raise (the CPU-only decode path is
  no card's; the two-GPU modes are unit 6's).

### Tests run, and what they said

`serve/test_ik2_host.py`'s `test_the_cpu_lane_goes_as_the_engine_reads_it` (new): each lane setting goes as it is,
the note names them, `--threads 8` (ARGS') is a note and not in "env", the three refusals raise by name.
13/13 OK (`/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ik2_host`). Step 5 adds the `--threads 0`
case to the same test.

## Step 3 - the host's joined step admits the CPU lane's rows

`1034d1afaa` (src/ik2/ik2_off.cuh, src/ik2/ik2_off.cu, src/ik2/ik2_main.cu; +115/-11), per the manager's 12-30
decision: the lane keeps saguaro-ik2's own F32 rows; the lane takes the experts the dynamic cache does not hold
when the step needs them - no second, fixed tier beside the cache; the switch off by default until a card run
shows the gain; saguaro-ik2's own behaviour unchanged. Step 1's items 1-3, answered.

### Old lines before/after

- **The load initialises the lane under `g_off_dynamic` too** (`ik2_main.cu:15471-15490`). Before:
  `lw = g_two.want || g_kv_streaming ? "0" : le && *le ? le : lane_def;` with `if (lw != "0" && !g_off_dynamic)` -
  the lane never came up on the host's mode (step 1's item 2). After: under `g_off_dynamic`, `SAGUARO_IK2_LANE`
  naming it (any value but 0) is the lane on - `"auto"` has no cost split to decide there, the joined lane takes
  every miss - and unset stays `"0"`, so the host's default does not move; the guard is `if (lw != "0")`. A
  hosted-build-only NOTE at the load (`:15483-15487`, `#ifdef SAGUARO_IK2_HOSTED`) says the lane is on and where
  to turn it off (`SAGUARO_IK2_LANE=0`), RULES 7's "say which today"; `lane_init`'s own line names the threads
  and the figures. saguaro-ik2's own modes are untouched: `le` as given, `lane_def` as it was.
- **The join admits the lane** (`ik2_main.cu:19070-19075`). Before:
  `one = g_host_join && g_off_dynamic && !g_lane && ik2plan::par_join_rows_per_round(...) > 0` - the `!g_lane`
  kept every lane start off the join (step 1's item 1). After: the `!g_lane` is gone; with the lane on, the rows
  share the pass as before.
- **par_step's `g_off_dynamic` branch gains the lane's arm** (`ik2_main.cu:9312-9351`). Before: per round,
  `off_cache_plan(..., nullptr, ...)` (the cls thrown away) + `off_fetch_copy` + `join_row` per row - every miss
  over the bus (step 1's item 3). After, with `g_lane`: `off_cache_plan` as always but its cls kept
  (`g_offs.cls_dyn`), the round's first row's misses posted to the lane **before** the copies
  (`off_lane_post` - new, `ik2_off.cu:600` kernel, `:881` wrapper, declared `ik2_off.cuh:106`: the plan's
  `LaneJob`/`LaneState` write, the row's `x` at `kLaneJobX`, the `seq` released as `off_lane_plan_kernel`'s
  does - `__hip_atomic_store` under HIP, a volatile store else; a row with no misses leaves `ls->n = 0` and does
  not raise the `seq`), `off_fetch_copy` as before, then per row: the card's hits in `ik2_exact.h`'s sums
  (`off_gate_up_x` / `off_down_x` over the cls - the one-token path's lane-parity kernels, the row's own `x`),
  `off_lane_wait` into `y`, `moe_combine_conv` as always; the next row's job is posted once this row's has been
  waited for (the mailbox holds one job, as the token path's does). The old loop is kept in the `else` - lane
  off, byte-identical behaviour.
- **The token path's staging-tier lane branch is gated `!g_off_dynamic`** (`ik2_main.cu:5795-5799`). Before:
  `if (g_lane)`. After: `if (g_lane && !g_off_dynamic)` - under the dynamic cache the staging lane would be the
  second, fixed tier the decision refuses; there the rows keep the card-only path until a step asks the join.

### The tricks, and where they went

- **The cache's plan stands untouched.** `off_cache_plan`'s admission, heat, ghost and fetch list are as they
  were; the lane's arm only keeps the cls and posts the misses. An expert the lane computes is still fetched for
  the next steps (the decision's "the lane's admission must not slow the cache's") - the fetch list comes from
  the plan, not from what ran.
- **The lane runs on saguaro-ik2's own Server** - its F32 rows (`ik2_cpu.cpp`'s arithmetic, the manager's M1),
  its `hy4::Lane` threads, its NUMA pieces. Inkling's own pool copy stays where it is because the old program
  still needs it (the `SAGUARO_IK2_CPU` path, `ik2_main.cu:12941`, and the two tests) - the plan's "the old
  program must build and run until the switch-over"; S6 takes the lane to the shared CPU set.
- **The lane runs beside the copies, not after**: the first row's job is posted before `off_fetch_copy` (the
  plan's overlap, step 1's "Overlap with the card", in the joined step); each later row's job rides behind its
  predecessor's wait.
- **The switch is off by default**: unset `SAGUARO_IK2_LANE` stays `"0"` under `g_off_dynamic`
  (`ik2_main.cu:15474`), so the host's default does not move until a card run shows the gain.

### Tests run, and what they said

CUDA build of `saguaro-ik2` + `saguaro-model` (nvcc 13.1, arch 75, `-j6` nice, `SAGUARO_HOST_IK2=ON`):
rc 0, the only warnings the file's pre-existing unused ones and the hosted build's known unreachable-loop remark
(`scratch/cuda-step3-build.log`; re-run clean after step 5). `nm`: the eight `off_lane_post` symbols in both
binaries; the NOTE string in `saguaro-model`'s strings and not `saguaro-ik2`'s (the `#ifdef` holds). The split's
arithmetic is tested CPU-only in step 5 (`tests/ik2_lane_join_test.cpp`); the lane's rows' arithmetic against the
card's in step 4. No GPU run here - the card runs are owed (below).

## Step 4 - M1's parity number: the lane's F32 rows against the card's, as numbers

`62c78d676b` (tests/ik2_lane_parity_test.cpp, CMakeLists.txt). The plan's step 4, verbatim: state the difference
as numbers in a CPU test; do not change the arithmetic of either side here. Neither side's arithmetic is changed.

### What the test does

The lane's rows (`ik2::cpu::nvfp4_rows` - `ik2_cpu.cpp`, the Server's F32 arithmetic) against the card's rows
(`ik2_exact.h`'s reference - the sums the `off_gate_up_x` / `off_down_x` kernels match) on the same expert,
NVFP4, C 2304 / F 1152, the three shares apart: the card's FP16 rounding of `h` (the card's rows round `h` to
FP16 between gate/up and down; the lane's do not), the orders' and libm's share (the lane's F32 sums against the
reference's), and the whole against the whole. The target compiles `ik2_cpu.cpp` on x86 with
`-ffp-contract=off` (no fused multiply-add the reference does not have).

### The numbers (this CPU; the lane's rows run the `avx` form)

- The card's rows against the same sums without `h`'s FP16 rounding: **7.184e+00 at most** - 0.035 of the
  rounding's own bound. The rounding is the card's, bounded, and not the lane's to fix.
- The lane's F32 rows against the card's rows without the rounding (orders' and libm's share): **1.035e-01 at
  most** - 4.825e-07 of the down sums' scale.
- **M1's parity number** - the lane's F32 rows against the card's rows, the same expert, both shares in:
  **7.238e+00 at most, 2.682e-05 worst and 5.561e-06 mean of the down sums' scale**; the card's rows' scale is
  7.547e+04 at most, and the two sides differ by **9.591e-05 of it**. Per the decision: rounding differences
  between a card's sum and the lane's sum are accepted, bounded here - not a reason to refuse the join.
- 6913 checks, 0 failed.

## Step 5 - the join's split test on the CPU, and the serve test's --threads 0 case

`3b10ddab37` (tests/ik2_lane_join_test.cpp, CMakeLists.txt, serve/test_ik2_host.py) and `8d663c2a41` (the
allowlist pair - a pre-existing lint miss this job's gate run found, fixed per ref/RULES.md:12; details below).

### The join's split test (tests/ik2_lane_join_test.cpp)

The plan's step 5's test, CPU-only: the rows split between the lane and the card give the same sums as all on
one side (fake card), 1 / 2 / 4 chats, a give-way during a step.

- **The lane's side** is saguaro-ik2's own lane rows: `ik2::lane::rows` (`src/ik2/ik2_lane.cpp`'s `rows()`, the
  Server's arithmetic) cut into the Server's pieces (`kGuRows` 32 / `kDownRows` 48), on the lane's four sources
  (`ik2_lane.cpp`, `hy4_lane.cpp`, `ds4_iq_cpu.cpp`, `ds4_gguf_cpu.cpp`) against the fake's CUDA runtime names
  (the p3-mem-thread-pregrow compile-check pattern), without contraction as the engine builds them.
- **The card's side** is the fake: `ik2_exact.h`'s `row_dot` / `swiglu` - the reference the real
  `off_gate_up_x` / `off_down_x` kernels match (a card run owed holds them to it; `tests/ik2_off_test.cu` does
  on a card).
- **The split** is as `par_step`'s lane branch runs it: which pick goes where by the cache's held set, the
  weights, the combine's sum (`moe_combine_conv`'s first loop). T = 1 / 2 / 4 rows in one pass; three steps whose
  held sets move - a give-way takes an expert out (its picks the lane's), an admission brings one back (the
  card's again), an expert the lane computed is still fetched for the next steps. Every form the CPU runs
  (`rows_force`); the sums are compared to the bit against all-card and all-lane.
- **Result: 19 checks, 0 failed** - form `scalar`. This CPU has no AVX2 (`ik2::lane::detect()`), so scalar is
  the only form it runs; the `avx512` / `avx2` forms are card runs' (below). The two sides' rows are the same
  bits by `ik2_exact.h`'s rule - `rows_scalar` is `row_dot` itself (`ik2_lane.cpp:236-239`) - and the split's
  sums are the sums all on one side, to the bit.

### The serve test's --threads 0 case (serve/test_ik2_host.py)

`--threads 0` is the same HOST_WAY note as `--threads 8` - the host's lane sizes itself whatever `--threads`
says, 0 included (the lane's smallest width is the size trial's to give, never this flag's) - so it stays a note
and never becomes the lane's width (test_ik2_host.py:279-285). 13/13 OK.

### The pre-existing lint miss (8d663c2a41)

`tools/check_env_ban.py` was red on this branch before this job's first commit: `tools/gate/small_ram.py:677`'s
`SAGUARO_IK2_SLOT_DIR` read (`0baa86068b`, the small-ram step, `[skip ci]`) landed after the last regeneration
of `config/env_reads_allow.txt` (`36d8ce87ae`), and the read predates `2a2282eb71~1`. No commit of this job
touches `small_ram.py`, the allowlist or the tool. The remedy is ref/RULES.md:12's: the pair
`tools/gate/small_ram.py<TAB>SAGUARO_IK2_SLOT_DIR` in the allowlist, sorted. The name is an existing setting
(`serve/families/ik2.py` and `src/ik2/ik2_main.cu` already carry it), so no `docs/SETTINGS.md` row;
`gen_env_switch_table.py` scans the engine sources only, its `--check` unchanged. This job's files add no env
read - the tool flags `small_ram.py` alone.

### The gates, and what they said

- **ctest 294/294** (`scratch/build-cpu`, full build rc 0). The 12 `EXCLUDE_FROM_ALL` tests (ds4 x5,
  hipblaslt, env x2, idle_gate, glm_live_pf, granule x2) are registered but not built by default `ninja` -
  pre-existing; they are built explicitly here and all pass.
- **CUDA build of `saguaro-ik2` + `saguaro-model` rc 0** (nvcc 13.1, arch 75, `-j6` nice; re-run after step 5 -
  step 5 changes no CUDA source, so an incremental relink; `scratch/build-cuda`).
- **HIP `-fsyntax-only` of the files this job changed** (`src/ik2/ik2_main.cu` - two database entries,
  `src/ik2/ik2_off.cu`) clean for gfx1201, host and device passes. Run through
  `tools/hip_syntax_check.py`'s own configure (`scratch/hip_changed.py`: its `prepare` + `run_configure` once,
  then the entries' own flags with `-fsyntax-only`, nothing added) - the plan's gate is the changed files, not
  the 668-file sweep, so the sweep is not run. `ik2_off.cuh` rides with the `.cu` entries; step 5 changes no
  CUDA/HIP file.
- **`tools/check_env_ban.py`**: 3207 reads, all in the allowlist (2353 pairs), rc 0 - after `8d663c2a41`.
- **`serve.test_ik2_host`**: 13/13; `serve.test_legacy_env_warn` + `tools.test_settings_doc`: 23 OK.

## Card runs owed (the manager's)

1. **Lane against none**: the host with `SAGUARO_IK2_LANE=1` against `=0`, the same features both sides - the
   gain that decides the switch (it stays off by default until a card run shows it).
2. **Host against saguaro-ik2**: the same features both sides - the old engine against the new host's speed
   (saguaro-ik2 is the speed to reach; the plan's mark).
3. **The card's rows against the reference on a card**: the join test's card side is the fake
   (`ik2_exact.h`); the real `off_gate_up_x` / `off_down_x` rows must be held to it (`tests/ik2_off_test.cu`
   does on a card), and `ik2::lane::rows`' `avx512` / `avx2` forms - this CPU runs scalar only - against the
   same reference.
4. **The give-way during a live step**: the join test moves the held set between steps; a real step's give-way
   (an expert evicted mid-step, fetched again, the lane's admission not slowing the cache's) is owed on a card.
5. **The hosted load's own lines on a card**: the NOTE at the load with the lane on, `lane_init`'s threads and
   figures, and the join's rows-per-round bound with the lane on.