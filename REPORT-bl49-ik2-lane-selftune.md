# REPORT-bl49-ik2-lane-selftune.md - Inkling 2: the CPU lane's size self-tuned on the answers' own tokens + load awareness (upstream "lane parity", ported by hand for 1.4)

PLAN-bl49-ik2-lane-selftune.md worked, step by step: three commits on `saguaro/q1-bl49-ik2-lane-selftune` (base
787bbb30a), each ported by hand from upstream's commits into our layout and `SAGUARO_*` names - never merged or
cherry-picked (upstream read with `git show <sha>` from this repo's object store). No GPU, no engine run, no
`nvidia-smi`: every check here is CPU-only in this worktree (the new unit test, syntax checks, and the
`saguaro-ik2` build). `serve/qfn_engine.py` untouched (generated-file rule). The card batch is the manager's
(deliberately not run here) - its exact commands are below.

## Step 1 - the down pieces read their input from the worker's own copy (commit 37b75f05c, upstream 180ebe40c)

src/ik2/ik2_lane.cpp:786 `Server::compute` - read in place, a job's down pieces ran several times slower on all
workers at once while the h lines the gate / up pieces had just written from every core were still passed between
them (one-expert jobs mostly; on two sockets ~5x on every job - mangonel is two sockets). The exact port: a
`static std::atomic<unsigned long long> jobs{0}` (:797) names a job; each worker keeps its input in a
`thread_local Own` copy made once per (job, piece) (:800-805); the gate / up pieces' `xin` is read from the copy
only when the job is split over pieces (`parts_ > 1`), the down pieces always read their `hk` from the worker's
own copy. The same values, so the same bits. Verified with `g++ -fsyntax-only -std=c++20` (clean).

## Step 2 - the lane's size tried round by round on the answers' own tokens (commit 85ab94aba, upstream e3161035d + a9132b27d + d16c7f7a1)

The load's timing (single calls on an idle lane) cannot rank the sizes - what a size is worth shows only while the
GPU, its driver's threads and the thread that waits for it share the CPUs with the lane. So under
`SAGUARO_IK2_LANE_TUNE` (on by default where lane parity runs and `SAGUARO_IK2_LANE_THREADS` is unset; `=0`: the
load's timing's size, as before; `>1`: the decoded tokens between two looks; an explicit `SAGUARO_IK2_LANE_THREADS`
disables the trial - ik2_main.cu:14332) the lane is made at its largest - every logical CPU of the process but one,
left to the waiting thread - with the threads past the size in use asleep, and a trial measures the candidate sizes
on the decoded tokens only.

**The decisions live in a header, the house way** (src/ik2/ik2_tier.hpp + tests/ik2_tier_test.cpp's pattern):
src/ik2/ik2_lane_tune.hpp (new, namespace `ik2::tune`) holds every decision the trial makes as pure functions -
`block()` (a block's value: its six tokens' mean, a token counted at 3x the block's median at most), `climb()` (the
first round's cut: no further than a size `kLtCut` 1.4x slower than a smaller one, in two blocks running, in a round
no other program worked in - `Go` / `Retry` (one slow block proves nothing) / `Cut` (the size and the ones above
leave; the ones above never tried) / `Redo` (a dirty round: the round again)), `round()` (the sizes that leave: by
each size's best block from the second round - one slow block drops none, and never after one round, a9132b27d - or
by more than `kLtCap` with 2.5 standard errors and more to spare from the fourth on, d16c7f7a1; and the trial's end:
every size left as good as the best within `kLtTol` for sure or measured to `kLtRes`, or `kLtMaxR` rounds), `take()`
(the smallest size not behind the best by more than twice its own measured noise - sizes that cannot be told apart
leave the most CPUs to other programs; every logical CPU but one only when measured the best beyond doubt, `kLtTop`;
a look again keeps the size in use unless another beats it by more than the noise and `kLtCap`), `others()` (the
other programs' CPUs over a window of the last looks), `begin()` (a trial's sizes: the ladder's whole, or the size
kept and the ladder's on either side of it), `mean` / `diff` / `drop`. The engine (src/ik2/ik2_main.cu:7020-7270,
`g_lt` + `lane_tune_size/break/cpu/setup/done/round/round_begin/round_dirty/token`) keeps the tokens' timing, the
other programs' CPU reads, the lane's `set_active` and the calibration file's lines, and asks the header for every
decision - so the engine and the unit test read the same rules.

**The engine's hooks** (all in ik2_main.cu): `lane_init`'s tail (:7430-7436) sets the trial up when the size was
left to the engine (`threads < 0`, i.e. `SAGUARO_IK2_LANE_THREADS` unset) and resets it otherwise; the start line
"lane parity: the CPU lane on %d threads" (:7437) now names the size in use (`active()`, not `threads()`);
`fast_token` (:7456) feeds every token (`lane_tune_token`); `fast_block` (:8282), `forward` (:9798) and the two
request-start sites - the serve thread's GEN (:15629) and solo's loop (:15868) - end a run of measured tokens
(`lane_tune_break`: a prompt read, a new request or a drafted window's tokens are never measured, nor the first
tokens after one). A round tries every size once, in turns up and down so a drift meets every size alike; the trial
waits while other programs use 1.25 CPUs or more over two seconds (the rounds measured before stay) and runs beside
a PC never quiet for 1,500 decoded tokens. The size kept is written beside the calibration (`SAGUARO_IK2_CALIB`'s
file, key `...|size|h<the share of the experts in host memory>`, with the rounds and the noise it rests on); later
starts read it back and skip the trial. Looked at again every 2,000 decoded tokens (twice as far apart each time it
agrees). `SAGUARO_IK2_LANE_TUNE_LOG=file`: every token's size, time and state.

**The lane's machinery alongside** (steps 2-3 share it): src/hy4/hy4_lane.hpp/.cpp - `Lane::set_active(workers)` /
`active()` (the workers past `workers` parked - asleep, out of the jobs; an item's work is the same whoever does
it; a lane of a size asked for keeps its measured reserve), `Lane::cpus()` (the logical CPUs this process may run
on: Linux `sched_getaffinity` through `process_mask`, Windows the process affinity mask, else the system's),
`cpu_times_own()` (the CPU time over the CPUs this process may run on - exact under an affinity mask, each CPU's
/proc/stat line summed - else `cpu_times`' whole PC); src/ik2/ik2_lane.hpp/.cpp - the free `logical_cpus()` /
`cpu_times()` / `cpu_times_own()` and `Server::set_active/active` over them.

**Docs**: docs/SETTINGS.md gains the `SAGUARO_IK2_LANE_TUNE` row after `SAGUARO_IK2_LANE_ROWS` (upstream's final
wording, `IK2_*` -> `SAGUARO_IK2_*`; no `LANE_WAIT` row - out of scope, see Notes).

**Tests**: tests/ik2_lane_tune_test.cpp (new; registered in CMakeLists.txt beside `ik2_tier_test`) - CPU-only, no
GPU, no clock: the block's median cap; the climb cut (Retry then Cut - the slow size leaves with its block, the
ones above never tried; within the cut: Go; a dirty round: Redo); the early drop (nothing after one round; one slow
block drops none; the best-block rule); the late drop (a size consistently behind leaves at the fourth round; one
within the cap stays); the end (measured to the resolution: over, both stay); `max_rounds`; a look again's kept size
leaves on evidence only; `take()` (all alike: the smallest; every logical CPU but one within `kLtTop`: the other is
kept, beyond it: that size; a look again keeps the size in use unless clearly beaten); two whole trials on
synthetic timings through a `run_trial` simulator of the engine's flow (the widest size far slower: cut in the
first round, the smaller of the two alike sizes kept; every logical CPU but one measured best beyond doubt: kept);
the `others()` ring; `begin()`'s look-again sizes. **Passes** (direct `g++ -std=c++20 -Wall -Wextra` build and
`ctest -R ^ik2_lane_tune_test$`: 1/1, "ik2_lane_tune_test: ok").

## Step 3 - the load rules (commit 420b7fe65, upstream 9a80ef01c + fbec109ea)

- Outside a trial the lane gives back the CPUs other programs need beyond the free ones (by the last half second:
  at once), half of its size at most - and now **never under a thread a core but one**: ik2_main.cu:7184-7186,
  `lane_tune_size(max(max((pick + 1) / 2, min(pick, phys - 1)), pick - max(0, need)))`. fbec109ea's floor replaces
  9a80ef01c's `min(pick, load_pick)`: a lane that gave whole cores away to low-priority work lost more than it
  left (measured upstream); the second threads of the cores are what it gives back. On mangonel (2 x 10-core AVX1
  Xeons) a kept size never falls below nine of the twenty physical cores while stress or a build runs beside the
  engine.
- `LaneTune` gains `phys` (ik2_lane_tune.hpp:30); `lane_tune_setup` sets it (ik2_main.cu:7093).
- The load's timing's candidate sizes count the logical CPUs **this process may run on**
  (`ik2::lane::logical_cpus()`, `sched_getaffinity` through hy4's mask) where they counted the whole PC's
  (ik2_main.cu:7330-7332): under an affinity mask (taskset, a container) the PC's count made a lane far wider than
  its CPUs a candidate, and now and then the idle timing kept it.
- docs/SETTINGS.md's row carries the final wording ("never under one thread a core but one").

## Verification (all CPU-only, in this worktree)

1. `g++ -fsyntax-only -std=c++20` on src/ik2/ik2_lane.cpp + src/hy4/hy4_lane.cpp (the lane's machinery): clean.
2. `ik2_lane_tune_test`: built directly (`g++ -std=c++20 -Wall -Wextra -Isrc`) and through ctest in the build dir:
   1/1 pass, after the step-2 and step-3 rebuilds (the header's rules unchanged by step 3; the test re-run both
   times).
3. `saguaro-ik2` built: `cmake -S . -B scratch/build-ik2-lane-tune -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   -DCMAKE_CUDA_ARCHITECTURES=75`, then `nice -n 19 cmake --build ... --target saguaro-ik2 ik2_lane_tune_test -j 8`
   - a NEW build dir, as the rules ask. Success after both steps; no new warnings from the ported code (the build
   shows only the pre-existing ik2_kernels.cu / ik2_main.cu #177-D unused-function remarks). `MAYA_BUILD_TESTS`
   defaults OFF here (tests/CMakeLists.txt does not exist), so the test target needs `-DMAYA_BUILD_TESTS=ON`.
4. No GPU run, no engine run, no `nvidia-smi` (the plan's rules); nothing outside the worktree touched (scratch/
   holds the upstream reference diffs and the build dir; untracked, not committed).

## GPU / card-machine tests left for the manager (deliberately not run here)

mangonel, Inkling 2 Mini, the plan's card (gpu01; the shipped configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json points
at card 2 - set its `"gpu"` to the plan's card). The engine under test is this branch's build:

```sh
# 0. the engine (from the repo root; the config's exe is bin/saguaro-ik2):
cmake -S . -B scratch/build-ik2-lane-tune -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
nice -n 19 cmake --build scratch/build-ik2-lane-tune --target saguaro-ik2 -j 8
mkdir -p bin && cp scratch/build-ik2-lane-tune/saguaro-ik2 bin/saguaro-ik2

# 1. the idle arms - --bench is the standard (decode on three questions, prefill at 2k / 8k; it refuses a machine
#    under CPU load >= 2 by design, so these run with none).  SAGUARO_IK2_LANE=1 forces lane parity on both arms
#    (unset = the engine's choice); SAGUARO_IK2_CALIB=0 keeps every start a fresh trial / fresh idle timing (no
#    calibration file read or written - drop it to keep the PC's learned size instead):
SAGUARO_IK2_LANE=1 SAGUARO_IK2_CALIB=0 python3 saguaro.py \
    --config configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json --bench \
    --bench-tokens scratch/bench-tuned-idle.json
SAGUARO_IK2_LANE=1 SAGUARO_IK2_LANE_TUNE=0 SAGUARO_IK2_CALIB=0 python3 saguaro.py \
    --config configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json --bench \
    --bench-tokens scratch/bench-fixed-idle.json

# 2. the load arms - --bench's quiet check refuses the load by design, so the load numbers come from the server
#    and a fixed greedy request (tok/s = the DONE line's generated / decode_ms), the same both arms.  Give each
#    request 256+ tokens so the tuned arm's trial finishes (32 warm tokens, 6 a block, 4+ rounds):
stress-ng -c 10 --metrics bogo-ops &   # 10 CPU stressors; keep them through both runs, then kill %1
SAGUARO_IK2_LANE=1 SAGUARO_IK2_CALIB=0 python3 saguaro.py \
    --config configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json &
#    send the same greedy (temperature 0) prompt to its port; record the DONE line and the answer's tokens;
#    stop the server; repeat with SAGUARO_IK2_LANE_TUNE=0 added for the fixed arm; then kill the stressors.

# 3. greedy identical - a lane's size changes who computes a row, never the row; the two arms' token streams
#    must be equal (and the load arms' recorded streams too):
python3 - <<'EOF'
import json
a = json.load(open('scratch/bench-tuned-idle.json'))
b = json.load(open('scratch/bench-fixed-idle.json'))
print('identical:', a == b)
EOF

# 4. what to record: saguaro-bench.txt's decode tok/s per arm; the engine's stderr "lane size:" lines - the start's
#    "lane parity: the CPU lane on %d threads", the trial's "trying ... threads", "N threads kept (the load's
#    timing said M) after R rounds on T of the answers' own tokens, noise X%", and under load the waits and
#    "N of M threads while other programs use X CPUs" lines; stress-ng's bogo-ops.  Expectation: the same greedy
#    tokens on both arms; tuned >= fixed under load (the trial never gives a whole core away: a thread a core but
#    one at least), and tuned >= fixed idle or within noise (the trial keeps the smallest size within its own
#    noise of the best).
```

## Notes

- **Not ported, on purpose**: `SAGUARO_IK2_LANE_WAIT` / `ik2::lane::relax()` (upstream waits a token's end in short
  pauses between looks at the stream - a separate feature, not among the plan's steps); and upstream 87921685a
  (the decode mode under a forced `IK2_TIER_ORDER`) does not apply: this tree's `ik2::tier::forced_order` lives only
  in src/ik2/ik2_tier.hpp + tests/ik2_tier_test.cpp, and ik2_main.cu has no decode-mode prediction block for that
  commit to touch.
- The engine's `lane_tune_*` code is upstream's, by hand: the same constants (`kLt*`), the same rules and the same
  comments' reasoning, under `SAGUARO_*` names; the decisions extracted to ik2_lane_tune.hpp so the CPU unit test
  reads them (upstream keeps everything in ik2_main.cu, untestable without a GPU).
- `scratch/` holds the upstream reference material (`up-*.diff`, `up-final-*`) and the build dir - untracked, never
  committed; the plan's rules keep every temp file inside it.
- REPORT-bl49-ik2-lane-selftune.md is named by the shared info/exclude (line 563), so it is force-added past it -
  the house way for a deliverable of this kind (FIX-REPORT.md likewise).