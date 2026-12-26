# mac-both-review-142 - review of the Mac's merged 1.4.2 branch

Verdict: **MERGE**. No fault found; nothing fixed, so no per-step commits (steps 1-5 changed no
tracked file; scratch/ is ignored). The only commit is this report.
Base: `9cb6cab422`; reviewed: `git diff 9cb6cab422..HEAD` without *.md (13 files, +214/-28):
the slot's K/V that shrinks to a shorter new chat (1071ad8ecf + fixes), the expert arena's regrow
start (d0ff570445 + fixes, reviewed MERGE in REPORT-mac-regrow-start-review-142.md), and the slot
rule for a chat whose old conversation could not be saved (10f5843da1). ref/RULES.md binds.
CPU only: no card run, no engine, no nvidia-smi/ROCm load. Builds/tests under scratch/.

## Step 1 - builds (generate.cpp is shared by CUDA, HIP, Metal)

- CUDA: the QFN engine built for sm_75 - `scratch/build-cuda`, configure per tools/build.py's own
  line with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (explicit, no native detection) +
  the pinned ggml; `cmake --build --target saguaro-qfn -j 6`, niced: rc=0, 257 targets incl. the
  .cu objects and generate.cpp; the binary linked (scratch/cuda-build.log).
- HIP: configured once through tools/hip_syntax_check.py's own `prepare`/`run_configure`
  (rocm-7.1-syntax, gfx1201, pinned ggml; 673-entry database, scratch/hip-syntax/), then
  `-fsyntax-only` via the tool's `entry_command` for the changed files only - the full 668-file
  sweep was NOT run (the integration runs it once). The one changed TU with a HIP entry is
  `engines/qfn/src/program/generate.cpp`: CLEAN (957 warning lines, all pre-existing - none on a
  changed line). The other 12 changed files have no HIP entry: headers (slot_persist.hpp,
  read_beat.hpp, kv_grow.hpp, broker.hpp, unified_drain.hpp, mac_facts.hpp), Metal-only sources
  (window.cpp, kv_grow.hpp, kv_grow_test.cpp), and tests (the configure sets MAYA_BUILD_TESTS=OFF).
  Files with no HIP part need no HIP check - these have none of their own; what they declare is
  compiled into generate.cpp on HIP, which passed.

## Step 2 - the save rule (slot_take_after_save, slot_persist.hpp:53)

`saved ? go : busy ? wait : go_unsaved` matches persist_slot's contract exactly: `busy` is set only
on the "engine has the slot's state in use" path (generate.cpp:19336-19339 - groups in flight,
device sync, drafter, pass runner); a real save failure (park_body/turn_capture) returns false with
busy unset; every early `return true` (no session dir, save not wanted, already saved, a queued turn
save landed now) is a `go` - nothing to wait for and nothing lost.

- **busy -> wait**: the takeover path (generate.cpp:20963-20966) returns no_room with more=1 - the
  server asks again (its last-resort count ignores more=1 answers, :20830), so a busy engine makes
  the new chat wait and never refuses. pipe_drain runs just before (:20956), so the only busy
  causes left are transient (drafter / pass runner / sync / the adaptive thread); the wait resolves.
- **failed save -> log once, the new chat runs** (:20967-20969): one outcome line per takeover
  event, beside persist_slot's own pre-existing failure line - two lines per event, never per turn.
  A failed save is not a refusal: the request runs (the rule the header states: a save is a cache).
- **Every caller of persist_slot followed**: slot_drop_save (:19361 - assigned, never called: dead
  since before this branch); save_for_give (:19866 - busy -> SaveTry::Busy, untouched); the
  takeover (:20959 - the changed one); MEM-9 host pressure (:23259 - a failed save just does not
  park this tick, the monitor re-asks, untouched); turn end (:23765, turn=true, untouched);
  elastic idle (:23978 - a failure keeps the slot for a later try, untouched); engine end
  (:29242, untouched); and the fast lane's light save via ReadBeatState (read_beat.hpp:239 - a
  failed light save returns false, the lane falls back to the queued way, which persists again with
  the busy handling above; the lane's std::function has no busy/next_imgs slots, so it cannot use
  SlotTake - it does not need to: giving the lane up is not a refusal).
- **The old chat's later return is read again correctly**: go_unsaved fires only on an idle slot
  (`!sl.active`, :20955; an active slot is refused at :20842), a turn save in flight is landed by
  persist_slot before the takeover (land_turn, :19312), and a failed save writes nothing - the old
  conversation's tokens are the client's to resend: its return restores from its turn saves when
  they exist (adm_saved matches tokens AND picture keys) and otherwise re-reads from the prompt.
  No path loses a token the client did not resend, and no path refuses a request over a save.
- **No flood, no per-turn cost**: turns of the same chat never reach the block (`continues` at
  :20947 is true - the held conversation continues), so a folder that fails every save logs and
  slows only takeovers (one event = two lines), not turns. The busy-wait logs one no_room line per
  server retry (~2 s apart) - the same shape every other no_room wait has.

## Step 3 - the shrinking slot

- **A running or saving chat cannot lose rows**: the trim note (kv_take) is recorded only at the
  admission of an idle slot (queued: :21110 after `sl.active` was refused; lane: read_beat.hpp:250
  after the active/reading checks at :187); notes are per-slot; the resize is deferred to the slot's
  next step (kv_fit, window.cpp:3841-3854) - never while a window is in flight ("the resize swaps
  tables all the slots share", :3896); and the trim never cuts below what that step writes
  (`kv_trim_cap` = max(noted, cells) rounded to a step, floored at the first capacity, capped at
  max_cells, kv_grow.hpp:77). The taken path clamps `used` to `from` (:3847): a new chat rewrites
  its K/V from cell 0, a continuing read keeps the rows below its resume. The taken <-> shrink_to
  invariant holds at all five assignment sites (window.cpp:393, 3844, 3889, 3900, 3990).
- **The size is right again when the chat grows**: kv_fit regrows whenever `cells > cap`
  (window.cpp:3855), in steps, and the cap rules are pinned (kv_grow_test's 5 new kv_trim_cap
  checks, mac_facts_test's 6 new arena-short kv_take_cap checks).
- **The arena regrow after a taken trim** goes through the drain, in its steps: kv_fit counts
  kv_taken_ (:3851), generate.cpp's foreign_unified_tick notices it (:23414) and calls
  udrain->kv_gave() - the same "the size that brought a warn was with those cells in memory" reset
  lasting_warn's give does (unified_drain.hpp:481); the old immediate `arena_regrow` in kv_take
  would refill a set SAGUARO_METAL_ARENA_GB whole, also while macOS warns. Pinned by the
  unified_drain_test how==2 case. Caveat: with SAGUARO_METAL_UNIFIED_DRAIN=0 the tick returns early
  (udrain==nullptr) and a taken trim does not regrow the arena directly - the same drain-off shape
  the regrow-start review left as the manager's open question 3; the switch's default is ON.
- **CUDA and HIP behave as before, except the intended rule**: `window_kv_take` is the empty
  CudaStep seat (step_cuda.cpp:194), so the call moved out of slot_admit_fit (:21110) and added in
  the lane (read_beat.hpp:250) do nothing there - Metal-only, as the comment says. The drain hooks
  (add_slot :16237, foreign_unified_tick) are inside SAGUARO_GPU_METAL guards. What changes on
  CUDA/HIP too is backend-agnostic and is the branch's point: busy -> wait, a diverging checkpoint
  resume now persists (the shortslot review's fault 2), a failed save no longer falls through
  silently (fault 1). One note: the PFMULTI test path (:27555, SAGUARO_PREFILL_MULTI_TEST) used to
  get a Metal note from slot_admit_fit and no longer does - a test-only harness that drops the
  slots' conversations anyway; no production effect.

## Step 4 - saves with pictures

The picture rule holds at every changed place: `continues` still compares tokens AND pictures
(`own_pics(sl.imgs, sl.ids.size())`, :20947, unchanged); the takeover still passes the request's
pictures to persist_slot (`&j.imgs`, :20960), and slot_persist_wanted's state_matches (unchanged)
makes a picture mismatch a wanted save; the lane excludes picture requests outright
(read_beat.hpp:180, `r.img` -> false), so its token-only outer check cannot meet a picture request -
and a picture slot taken by a text lane request still saves (its held keys vs the lane's empty
next: mismatch -> wanted). Pre-existing, unchanged by the branch, noted only: a malformed TEXT lane
request whose tokens continue a picture slot's placeholders would skip the save (the lane's outer
check is tokens-only) - the queued way persists there (own_pics in `continues`); the branch did not
widen or narrow this.

## Step 5 - tests (CPU only, each run alone, GPU hidden)

Builds: scratch/build-cpu (top level, MAYA_BUILD_TESTS=ON, no CUDA/HIP) and scratch/build-qfn
(engines/qfn standalone, SAGUARO_BUILD_TESTS=ON + conversation tests, no CUDA/HIP, pinned ggml),
both niced, -j 6, rc=0 (the engine set: 507 targets).

| Test | Result |
|---|---|
| slot_persist_test (engine; the branch's 3 new checks) | ok |
| unified_drain_test (the branch's kv_gave / no-CLEAR cases) | 283 checks OK |
| broker_test (add_slot pin) | 104 checks OK |
| kv_grow_test (the branch's 5 kv_trim_cap checks) | 29 checks OK |
| mm3_kv_host_growth_test | ok - not registered in a CPU configure (its block sits under MAYA_ENABLE_CUDA/HIP at CMakeLists.txt:1988), so built standalone (g++ -std=c++20, header-only arithmetic) |
| mac_facts_test | all passed - NOT in the plan's list; run because the branch changed mac_facts.hpp and its test (the arena-short kv_take_cap pins), CPU-only, same build |
| the engine's own set (ctest, scratch/build-qfn, CUDA_VISIBLE_DEVICES=, -j 1) | 196 tests: 192 passed, 0 failed, 4 skipped (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - AVX-512 gates this host does not have), 291 s |
| tools.test_arena_regrow | 7 tests OK |
| serve.test_paul_kv_180k_2 (pins generate.cpp's give-way source) | 16 tests OK |
| serve.test_paul_kv_giveway (pins generate.cpp's engine half) | 16 tests OK |
| tools.test_hang_2111_give_wait (reads generate.cpp's persist call site) | 5 tests OK |
| tools.test_planner_metal_lines (reads generate.cpp + mac_facts' footprint_cap) | 8 tests OK |
| tools.test_gen_region_map (generate.cpp's region anchors - code moved) | 26 tests OK |
| tools.test_delete_engine_refusals (reads generate.cpp's refusals) | 14 tests OK |
| serve.test_dashboard (reads generate.cpp's INFO lines) | 109 tests OK |
| tools.test_crash_trace_page_parity (reads generate.cpp) | 8 tests OK |

The Python set above is every test module that reads one of the changed C++ files (checked by path);
serve/test_read_rate_beats.py reads a different read_beat.hpp (include/saguaro/program/, the
runtime's, not the engine's) and tools/test_setup_qfn.py only cites generate.cpp line numbers in
docstrings - neither is a test of a changed file.

## What changed (this review)

Nothing in the tree: no fault found, so no fix and no per-step commits (steps 1-5 changed no
tracked file). serve/qfn_engine.py untouched. Two non-fault observations, left as they are:

1. The busy-wait sets room_ram as well as room_later (generate.cpp:20964), so its BRA line says
   "ram" for what is a busy engine - cosmetic (the retry protocol keys on more=1), and neither
   label fits; not worth churning a merged branch's admission path for.
2. window.cpp:3896-3897's comment ends mid-sentence ("...where a growth would") - comment-only,
   no testable behaviour, left.

## The manager's GPU / Mac checks (not run here)

1. CUDA + HIP full builds and the 668-file HIP syntax sweep (integration): the changed headers
   compile into generate.cpp on both; only generate.cpp was syntax-checked here.
2. Metal, the branch's own case (M2 Max 32 GB): a 446-token chat takes a slot after a 100K one with
   the arena short - the K/V trims to the first capacity at the chat's first window (no 2.3 GB kept
   for 10 minutes), the drain regrows the arena in steps afterwards (log: mem.unified_regrow_on /
   steps, no bulk refill while macOS warns).
3. Metal: a busy engine at a takeover - the new chat waits (no_room more=1 lines ~2 s apart) and
   runs once the save lands; a failed save (full folder) - one "goes unsaved, the new one runs"
   line per takeover, the old chat's return re-reads (or restores from its turn saves), and turns
   of a standing chat log nothing.
4. A card soak (CUDA/HIP) with two chats ping-ponging one slot under --session-dir: no unsaved
   conversation the client did not resend, no request refused over a save, no log flood.

## Open questions

- None blocking the verdict. The drain-off (SAGUARO_METAL_UNIFIED_DRAIN=0) arena-regrow shape after
  a taken trim stays the regrow-start review's open question 3 for the manager.