# REPORT-p9-branch-decode-measure - the ceiling step of p9-parallel-branch-decode: the tool, and the one missing log line

Base: saguaro/q1-int-14o's tip 44f97cb49. Branch saguaro/q1-p9-branch-decode-measure, three commits:
e9351f9d7 (the missing log line), 5e4eaf701 (tools/qfn/decode_branches.py + its tests) and 9a1347900 (the
step-trace input and the merged single table). The plan is the first step of plans/later/p9-parallel-branch-
decode (ref/idea.md, Ken 12-19): measure the side branches' share of a decode step per arch - the ceiling -
before any of them is moved to a parallel stream. No product change: the engine's only change is one more
switch-gated log line, off by default.

## What changed

1. **engines/qfn/src/program/generate.cpp (e9351f9d7)** - the per-window-width stage split now prints where
   the serve path reports. The window profiler already accumulates it per window width T
   (verify.cpp:3485, `prof_t_sum_[last_t_]`), but `profile_by_t_report()` (verify.cpp:3041) was printed
   from exactly one place - the generate path's SAGUARO_SPEC_T_CYCLE block (generate.cpp:30756-30758) - so
   a serve run (the T4 pair / P40 ceiling runs) had the per-stage ms/window line and nothing per 1 / 2 / 4
   rows. Two sites gain the line, each right after the `profile_report()` it belongs to:
   - the pipelined batch's idle block (generate.cpp:20001-20002): "saguaro batch GPU stages per window
     width, stage N (ms):" - gated by SAGUARO_VERIFY_PROFILE alone, like the line above it;
   - the serve decode-timing block (generate.cpp:28801-28804): "saguaro decode GPU stages per window width
     (ms):" (and the ", stage N:" variant for a split) - inside the existing SAGUARO_DECODE_TIMING gate.
   Off by default, zero cost off: `prof_on_` (SAGUARO_VERIFY_PROFILE) gates `profile_by_t_report()`, which
   returns the empty string and prints nothing when off - the same gate the adjacent `profile_report()`
   rides. Nothing else about either run changes; the two lines are the whole diff (7 insertions).

2. **tools/qfn/decode_branches.py (5e4eaf701, 9a1347900)** - the ceiling table from a run's own logs, the
   plan's deliverable. One invocation is one run: the stderr log, the stdout protocol log and (optionally) a
   SAGUARO_SPEC_TRACE step-trace file merge into the single table - the lines are told apart by their text, a
   merged 2>&1 capture works, and the trace file is recognised by its shape (every line "T accepted
   from_sfx round_ms draft-probs..."). Per window width (1 / 2 / 4 rows by default, --rows) the table sums
   the independent branches' stage times out of the engine's existing per-op timing and prints their share of
   the GPU stage time and - dividing by the per-width wall the trace gives, else the decode-timing line's or
   the window-cost line's - of the whole step; the MTP head and the conversation-cache copies (per-round /
   per-event figures) are printed beside it, every figure labelled with the line it came from and every gap a
   note. The profile slots pool exactly across a run's blocks (they carry sum-of-ms*n and window counts).
   Stdlib only, CPU only, no engine run. --json writes the figures for the record.

3. **tools/test_decode_branches.py (5e4eaf701, 9a1347900)** - 19 tests: the stage mapping, the by-T blocks
   and the ms/window fallback, the draft share, the park twins counted once, the PP / elastic lines, the
   batch lines, the trace recognition / parse / wall, the merged stderr+stdout+trace run, an empty log,
   main() + --json.

## Where the timing is - and is not (the plan's "find them in generate.cpp and the P4 units")

- generate.cpp and verify.cpp carry every figure the table uses; the two new lines are in generate.cpp.
- The P4 units (engines/qfn/src/sched/ - group_policy.cpp, read_run.cpp, the PLAN-p4-unit-N moves out of
  generate.cpp) carry NO timing lines of their own (no chrono, no ms figures - only the checkpoint-skip and
  group-policy sayings that moved with the code); whatever they timed lived in generate.cpp all along.
- The QFN engine has no NVTX: the tree's only nvtx3 user is the old src/core/glm_fast_path.cu (the non-QFN
  tree's GLM fast path), not the engine. The engine's step trace is SAGUARO_SPEC_TRACE (generate.cpp:30260,
  the generate path's per-round file), which the tool now reads as the per-width wall.

## The four branches (ref/idea.md) and where each is timed

| branch | the engine's figures | switch / where |
| --- | --- | --- |
| gate projections | the window profiler's "ab" (the GDN a/b gates), "z" (the GDN gate projection - the work verify.cpp names "the gate projection's branch") and "gate" (the QSA output gate) stage times | SAGUARO_VERIFY_PROFILE=1; the per-window-width lines above |
| attention indexer / block scores | the "q8+kv-idx" (indexer key projection), "q+q-idx" (query chain + indexer query), "scores+topk" (block scores + top-k) and "kv-resolve" stage times. "kv+idx append" mixes the K/V append (main path) with the indexer's append: printed, never summed | same |
| the MTP head | the decode-timing line's draft figure (per window), the "mtp ... ms/round drafting" line, the batch lines' "drafts ... ms after" / "drafts X" | SAGUARO_DECODE_TIMING=1 (decode timing); the mtp / batch lines ride --mtp / --batch-mtp |
| conversation-cache copies | the save: "saguaro serve: conversation cache: parked ... in X ms" (stderr), "INFO sess_event=parked ..." (stdout), "elastic idle: ... parked in X ms" (stderr); the restore's K/V staging: the PP line's stage_ms | always printed when the events happen |

## Tests run, and their results (CPU only - the brief's no-GPU rule held)

- **HIP syntax check, the brief's command** (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16`): src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201 - the same clean baseline
  int-14o recorded.
- **generate.cpp itself** is a .cpp, outside the syntax check's file list (it globs *.cu), and a direct
  single-file run of the tool fails on a pre-existing flag-set gap, not on this change: the strata target
  carries two crossing include dirs the .cu flag set omits (../../src for strata_fmt/sf_json.h and
  ../../runtime/conv/include for saguaro/conv/claims.hpp, engines/qfn/CMakeLists.txt:1456/1468). The file
  was syntax-checked with the tool's own qfn_command flags plus those two dirs (scratch/check_generate_cpp.py,
  kept out of the commit by scratch/'s ignore): rc 0, no errors - with the change in.
- **tools.test_decode_branches**: Ran 19 tests - OK (one assertion corrected during the first run: the by-T
  slots store ms-times-n pooled figures by design; the test now pins both the pooled and the per-window
  values).
- **Smoke run**: a synthetic serve log carrying every line the arms produce (scratch/smoke.log) plus a
  three-width step trace (scratch/smoke.trace) prints the full merged table - T=1/2/4 rows, gates/indexer/
  indep shares against GPU ms and against the trace's per-width walls (38.20 / 39.10 / 41.00 ms), MTP 11.26 %
  of the step, parks and restores counted once against 9168 ms of decode - and the stderr/stdout park twins
  counted once, not twice.
- Not run (left to the manager, below): every GPU run. No engine, no test binary, no nvidia-smi was started.

## What the manager must run on a T4 pair and a P40 to fill the table

The ceiling is the share the four branches take when they run IN LINE: SAGUARO_SIDE_MIXER=0. The switch
defaults to 2 on these cards through the arch stacks (SAGUARO_SM75_STACK on sm_75, the sm_61 table on P40 -
docs/SETTINGS.md), so the ceiling arm must name =0 explicitly; a production-state arm (the switch unset)
beside it shows how much the side mixer already hides. Per box:

1. Build this branch with the box's usual recipe (the engine is engines/qfn's strata target; CUDA:
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc as the brief notes).
2. Start a test copy of the box's usual serve config - the tools/card_tests/cardrun.py pattern, so the run
   gets its own engine log - with the engine's env carrying:
   `SAGUARO_VERIFY_PROFILE=1 SAGUARO_DECODE_TIMING=1 SAGUARO_SIDE_MIXER=0`
   and the usual args plus `--mtp --spec 3` (the MTP head; --batch-mtp needs --mtp --spec).
3. One run per arm; "rows" is the batch window's row count:
   - rows=1: one chat (the usual single-slot serving, or --batch 1), a few hundred tokens;
   - rows=2: `--batch 2` with two chats answering at once;
   - rows=4: `--batch 4` with four chats answering at once;
   - T4 pair only, the pipelined arm: `--pipeline-windows 2` (the layer split) with two and four chats -
     its idle block prints the batch per-window-width lines and the "by rows" lines;
   - traffic: the usual several-chats bench (docs/BENCHMARKS.md's several-chats table's method), with the
     conversations left to finish (parks) and re-asked from the cache afterwards (the PP stage_ms restores),
     so the conversation-cache figures exist.
4. Capture per run: stderr to p9-<box>-rows<N>.err, stdout to p9-<box>-rows<N>.out (a merged 2>&1 capture
   works too).  The generate path (a single-chat arm run without --serve) can also set SAGUARO_SPEC_TRACE=
   p9-<box>-rows<N>.trace - the per-round step trace; the tool reads it as the per-width wall.  Serve runs
   have no trace file: their per-width wall comes from the decode-timing line.
5. The table: `python3 tools/qfn/decode_branches.py p9-<box>-rows<N>.err p9-<box>-rows<N>.out
   [p9-<box>-rows<N>.trace] [--rows 1,2,4] --json p9-<box>.json`

Which log lines fill the table, per arm:

- per-rows gates / indexer / independent shares: "saguaro decode GPU stages per window width (ms):" and
  its "T1/T2/T4 (n=...)" lines (stderr; NEW in this branch; the request path), or "saguaro batch GPU stages
  per window width, stage N (ms):" (stderr; the pipelined path).
- the step wall and the MTP share: "saguaro decode timing: ... + draft X" (stderr, SAGUARO_DECODE_TIMING=1).
- MTP cross-checks: "mtp ... ms/round drafting (N rounds)" (stdout); pipelined: "saguaro batch (pipelined):
  MTP proposals ... drafts X ms after" and "saguaro batch: ms/window: ... drafts X ...".
- conversation-cache copies: "saguaro serve: conversation cache: parked ... in X ms" (stderr),
  "INFO sess_event=parked ..." (stdout), "PP ... stage_ms=..." (stdout), "elastic idle: ... parked in X ms"
  (stderr).
- cross-checks: "saguaro batch: stage N by rows:" (stderr, pipelined), "window cost (ms/round)" (stdout,
  the generate path with SAGUARO_SPEC_T_CYCLE only), "speculation ..." (stdout).

The tool notes every line a log lacks, so a run that did not produce a figure says which and why; nothing
is silently missing from a table.

## Open questions

1. The ceiling is measured on the UNFUSED window: SAGUARO_VERIFY_PROFILE=1 turns the fused conv+a/b, the
   shared-expert fork and the fused wait/rows off (verify.cpp's prof_on_ guards) - the same convention the
   existing profile_report uses, but the fused production window's shares can differ slightly for the
   affected ops.
2. "kv+idx append" (stage 9) mixes the K/V append (main path) with the indexer's append (branch) and cannot
   be split from the log: the indexer share is understated by the indexer-append part of that stage. The
   tool prints the stage separately and never sums it into a branch.
3. The MTP head and the conversation-cache copies are host wall figures (per round / per event), not GPU
   stream shares: their "share of the step" is the wall they could overlap, and on a layer split the
   drafter may already overlap (the pipelined MTP drafts run beside the next window) - the ceiling for
   those two is the overlap, not the sum.
4. Whether every --batch slot request reaches the request path's decode-timing block (site 2) was not
   traced to the end: the tool notes the lines a log lacks, and the pipelined arm (site 1) covers the T4
   pair regardless; a P40 batch run whose per-T lines are missing will say so.

## GPU / card work left to the manager

- The six runs above (T4 pair: rows 1 / 2 / 4 plus the pipelined arm; P40: rows 1 / 2 / 4), each with
  SAGUARO_SIDE_MIXER=0 for the ceiling; optionally the production-state arm (the switch unset) per box.
- `tools/qfn/decode_branches.py` over each run's logs, and the ceiling table filled from its output.
- The engine rebuild the new log line needs (this branch's three commits) before the runs.