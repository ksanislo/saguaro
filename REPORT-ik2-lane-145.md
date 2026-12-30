# REPORT-ik2-lane-145 - Inkling's CPU lane on the model host (PLAN-ik2-lane-145, MAP-ik2 S2 / M1)

Base `saguaro/q1-int-145-prep` (tip `1fdba0639f`). No card of any kind was used: no GPU test binary, no engine
start, no `nvidia-smi`/`rocm-smi` load. Every build, test and log is under `./scratch/`; relative paths only; no
`cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; nothing pushed; one commit per numbered step.

This report is written step by step as the plan is carried out; each numbered step below is its commit.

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

(The steps below are filled in as they are carried out and committed.)