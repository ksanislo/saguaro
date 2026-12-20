VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - p3-refusals-row6 (read-only review of `git diff d9b0d8a21..HEAD`)

Reviewed `d9b0d8a219a1e4f3f9effcb6897708c32b32b53d..HEAD` (`df9d92c13`; three commits: `e783e6715` the engine's
four sites + the wiring pins, `2fbbbdf29` the driver's stray branches, `df9d92c13` the REPORT) against
PLAN-p3-refusals-row6.md, REPORT-p3-refusals-row6.md, and the binding refs the plan names (ref/PLAN-p3-delete-
engine-refusals-2.md row 6, ref/BLOCKED.md, ref/REVIEW-RESULT.md, ref/REPORT-p3-delete-engine-refusals-2.md).
I read the full diff line by line, re-verified every site's wiring, every cited line number and every rule's
surface first-hand, re-ran all five plan-named harnesses one at a time, re-ran the CUDA sm_75 build (fresh
configure + build) and the HIP syntax check (the brief's command) first-hand, and re-checked the grep
post-condition. No code was edited; REVIEW-RESULT.md is the only file written. CPU only - no GPU, no engine
run, no `nvidia-smi`, no CUDA/HIP test binary (the builds are compiles; `saguaro-qfn` is linked, never
executed).

**No correctness bug found.** The four memory finish-word sites are correctly converted to holds-and-retries:
the happy path and every non-memory path are byte-identical (the hold loops break at once on success or on a
non-memory fault; no new protocol line is emitted on a path that succeeded; the launch-clear writes in-memory
flags only), no test was weakened (the two replaced pins assert strictly more, and the plan requires their old
subject - the `vram` ends - to be gone), no new lock is taken, and the new protocol emissions cannot interleave
(`protocol_printf` is one `write(2)` per line, documented lock-free - engines/qfn/include/strata/platform/
protocol_out.hpp:7-13). The verdict is MERGE-WITH-NITS on three nits (a stale doc comment, one report line
citation, and the `BWAIT -1` observability tail the report's open question 1 already escalates) and two
observations. The plan's conformance table is below; every item is done, one realised with a forced, disclosed
deviation (item 4 - the named harnesses cannot compile the serve loop; verified first-hand, and the fact
ref/BLOCKED.md - which the plan names as binding - already establishes it).

## The four sites, verified first-hand

1. **slot_yarn's tail** (generate.cpp:18718-18759): every shape of `why` (the rows, the failed move, the
   `SAGUARO_TEST_YARN_REFUSE` hook) holds - `BWAIT <slot> memory` once (gated by `sl.bwait_mem`), the stop
   still ends it `cancel` (:18732-18735), the give-way + `progress_beat` at `grow_wait::kRetryMs` (500 ms,
   grow_wait.hpp:38) 's pace, the 30 s repeat log. The retry is a fresh move: `yarn_move` sets `rope_level = 1`
   only after `qsa_rope_move` succeeds (engines/qfn/src/conv/yarn.hpp:77-80), so a failed move leaves the rows
   plain - the report's claim, verified. `device_fatal_if_sticky` before the wait is the one behaviour addition
   on a previously-waiting shape, and it is safe: it peeks and fires only on the sticky family (700/702/710/
   716-719 - device_error.hpp:34-47), never on a transient OOM; a poisoned card now exits fatally instead of
   waiting on a dead context. Disclosed in the report. `sl.tainted = true` on a failed move stays and is never
   cleared on a successful retry - conservative (it blocks the slot's cache reuse, generate.cpp:18437), not a
   correctness issue.
2. **end_slots_vram -> hold_slots_vram** (generate.cpp:19489-19515, call :19906): the group's slots hold (stay
   active, state whole), `BWAIT` once each, `w.next` set at the hold's pace. The staging gate (:19817-19825)
   sits a held slot's window out until the retry is due and respects `sl.stop` (a stopped held slot rides the
   checks below, which end it - slot_yarn's stop check, or slot_grow_or_end's at :18467-18470, or the verdict's
   own stop end); the launched window clears the hold (:19914-19922). The `commit_deferred` before the hold
   (:19897-19904) lands the stages-before-k's held-back commits, so the retry re-runs them - the re-run's
   row-idempotence under real pressure is in the report's owed GPU list, correctly. The gate does not change
   the slot_grow_or_end wait's behaviour: that wait never sets `w.next` (epoch stays in the past), so the gate
   never skips those slots - verified against :18494-18549.
3. **The solo one-shot's reply grow** (generate.cpp:28349-28388): holds with `BWAIT -1 memory` once, the give-
   way runs (`solo_host_fit_r`'s own reclaim + `park_tick`), `progress_beat` feeds the watchdog, the grow
   retries at the pace; a stop ends it `cancel` (:28384-28387); the P124e device-vs-host distinction stays a
   diagnostic in the log line.
4. **The solo prompt read** (generate.cpp:28042-28089, the fourth site the plan's own grep post-condition
   forces - `read_vram`'s `vram` end would have failed it; disclosed in the report, conforming not scope
   creep): the hold's classification matches the old end conditions exactly (oom = `vram_short(err)`; refused =
   `read_refusal` with the device well and not stuck-GPU, gated by the same `yielded_at < 0` / `!batch_fatal` /
   `!stop_req` guards the old ends carried). The re-lend is safe: `lend()` returns the participant's old loan
   before laying a new one (generate.cpp:20453-20459) - no double-lend. A retry's own nonfinite ends as
   #879 (:28086-28089); a stop ends it `cancel` (:28077, :28119); non-memory faults keep their ERR/exit ends
   (:28099-28118, unchanged). The `!read_vram` clauses removed at :28798/:28829/:28842 are dead-equivalent
   (the flag could only be set by the now-gone end).

**The driver** (serve/qfn_engine.py): the two dead branches are gone (the tail capture's BDONE drop :2343-2346,
the slot reader's held-read drop :2933-2939); #879's `nonfinite` handling is unchanged; D-053's last resort
(`_leave_slot`, :3130-3150, `ROOM_IDLE_REFUSALS_MAX`) is untouched and still the one site raising
`EngineOutOfRam`/`EngineOutOfVram`. The two serve modules that sound like they pin the removed branches do not:
serve/test_qfn_vram_finish.py pins `raise_bad_finish("vram")` raising nothing (unchanged since
p3-qe-refusals-reland) and serve/test_vram_refusal.py pins `engine_refusal`'s word-for-word ERR text - neither
reads the removed BDONE branches (checked statically; the coder ran both green, 5 OK each, alongside
test_delete_qe_refusals 13 OK and test_batch_admit_fallback 14 OK - not plan-named run modules, so I did not
re-run them; the driver diff touches none of their pinned paths).

**Generated-file check:** serve/qfn_engine.py IS the source in this worktree - its own header (line 2: "This
file is the source: edit it directly"), no `tools/saguaro/extract_qfn_engine.py` and no `engines/qfn/serve/
server.py` exist anywhere in the tree (verified by search), and direct edits are the established practice
(git history: `281ab3189`, `8d9d60955`). The preamble's source+generator instruction does not match this
repo's layout; the driver edit is a legitimate direct source edit. No other generated file is in the diff.

**Grep post-condition, re-verified first-hand:** no `slot_end(b, "vram"/"ram")`, no `finish = ... "vram"/
"ram"`, no `read_vram` in engines/qfn (rc 1); the remaining `slot_end` fin words are cancel / nonfinite / stop /
length only (:18468, :18733, :19017, :19027, :19078, :19187, :19204 - the `fin` variables compute stop/length/
cancel/nullptr only). The remaining `ram`/`vram` words are not finish words: the `ple_io` option's `"ram"` mode
(:4091, :5343-5344), the checkpoint source's `"ram"` labels and `ckpt_use` figures (:21392, :25823, :25830,
:25882, :26019, :26087, :26173, :26230, :26256, :26338, :26466, :26483, :26487), the driver's memory-figure
dict key (`info["vram"]`, serve/qfn_engine.py:1990), and the BADM admission marker / D-053 last resort
(:2870, :3142, :3146) - the marker's retirement belongs to p3-delete-qe-refusals, per the report's lineage and
ref/BLOCKED.md's successor table. The plan's post-condition is about finish words, and it holds.

## Findings

No correctness findings. By severity:

- **N1 (nit, stale doc comment):** engines/qfn/src/program/generate.cpp:18683-18685 still describes slot_yarn's
  return contract the old way - "1: it ended (the test hook's refusal, or a move that failed - a fault, not a
  memory short)". After `e783e6715` those shapes wait (return 2); return 1 is the stop's `cancel` end only
  (:18732-18735). The "2: wait (a busy card, or VRAM the give-way is working on)" clause no longer lists the
  new shapes either. Comment-only; a future reader would expect an end where the code now holds.
- **N2 (nit, report citation):** REPORT-p3-refusals-row6.md:32 cites the `hold_slots_vram` call as
  generate.cpp:19897; it is at :19906 in the tree (the report's other line citations - :18718-18759,
  :19489-19516, :19817-19825, :19914-19922, :28042-28095, :28351-28385, :28273, :28045, :28353 - all re-
  verified accurate).
- **N3 (nit, observability - part of the report's open question 1, manager's protocol call):** `BWAIT -1
  memory` leaves a `pause_waiting[-1]` entry nothing ever pops - the driver's pops (serve/qfn_engine.py:1526,
  :1535, :1542, :1930) are all keyed by real-slot lines (BT/BDONE/BRA/BRESUME), and the engine never emits a
  -1 one - so /metrics' `pause_view()` reports a phantom waiting slot until the engine restarts. And on a
  `--batch` engine the line routes to `slot_q[-1]` (the last batch slot's queue, :1545-1550); its reader yields
  `None` on it (:2924-2926), a harmless spurious heartbeat - the report's analysis, verified. The phantom
  `pause_waiting[-1]` entry is a consequence the report does not name; both ride the same decision the report
  escalates (accept `-1` as the main context's wait, or give the protocol a slot-less form - wire/schema.toml:
  1196 has no slot-less form, and `-1` is a valid i32, so nothing on the wire breaks today).
- **O1 (observation, test strength):** tools/test_grow_or_wait.py's `test_the_solo_prompt_read_holds` carries
  `assertIn("while (true) {", self.gen)` - weak standing alone (generate.cpp has many). The same test's other
  pins are strong (`read_vram` absent, the re-lend line, the `sp_ok` line), so the pin set is sound; noted so
  a future round tightens it. No previously answered assertion was weakened anywhere in the diff: the two
  replaced pins (`test_yarn_memory_short_waits`, `test_end_slots_vram_unchanged`) are repurposed to pin the
  deletion and assert strictly more than the old ones (BWAIT line, `bwait_mem`, `elastic_idle`,
  `progress_beat`, `device_fatal_if_sticky`, `return 2`, the staging gate, the launch-clear), and the plan
  requires their old subject - the `vram` ends - to be gone. Nothing changed from answered to refused.
- **O2 (observation, what the pins are):** the per-site tests are source-text pins - the established pattern
  for these lambdas since 1.3.11 (the file's own docstring: "the engine's grow-short wiring ... as the source
  states it: no GPU, no build"). They pin the wiring, not the runtime; the runtime behaviour of the four holds
  is owed to the manager as card checks (the report's "GPU work owed to the manager" lists them per site,
  including the hold's pace / launch-clear under real pressure and the re-run's row-idempotence). This review
  ran no GPU code; the builds are compiles.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Base int-14l; read ref/PLAN-p3-delete-engine-refusals-2.md row 6, ref/BLOCKED.md, ref/REVIEW-RESULT.md, ref/REPORT-...md | done (base `d9b0d8a21` is the int-14l tip, verified in git history; the report's lineage citations re-verified against the four ref files - row 6's three sites, the no-CPU-coverage blocker, the successor table) |
| 2 | The three sites (YaRN move, end_slots_vram, the solo one-shot) HOLD through p3-pause-engine's mechanism and retry when the Broker frees room (CTX-1: wait, never fail for memory; D-053/D-054: an error only if nothing could ever make it viable, else a slow path + log) | done (`e783e6715`; re-verified first-hand at generate.cpp:18718-18759, :19489-19515 + call :19906 + gate :19817-19825 + launch-clear :19914-19922, :28349-28388; the mechanism is the kHold branch the plan names - pause_path.hpp:108-114 - at the sites with no settle to retry at; the fourth site, the solo prompt read :28042-28089, is forced by the plan's own grep post-condition and disclosed - conforming, not scope creep) |
| 3 | Each site: the hold, the retry, the heartbeat reason, and the log line | done (each site: the hold - slot stays active, state whole; the retry at `grow_wait::kRetryMs`'s pace / the next settle; the heartbeat reason - `BWAIT <slot> memory` once, carried by the driver's PAUSE_LINES, serve/qfn_engine.py:715-720; the log line with the 30 s repeat) |
| 4 | Tests on gpu::fake / the pause path's existing harness for each site | done as disclosed, with the forced deviation: the named harnesses cannot compile generate.cpp's serve loop (verified first-hand - none of grow_wait_test / pause_path_test / grow_path_test / slot_fit_pair_test includes it; the sites live in main(); ref/BLOCKED.md, which the plan names, establishes the sites have no CPU-testable coverage). Realised: per-site wiring pins in tools/test_grow_or_wait.py (the harness that has pinned these very lambdas since 1.3.11) - 12 OK, re-run here; the mechanism harnesses the holds ride on, all re-run here green - grow_wait_test all passed, pause_path_test 86, grow_path_test 49, slot_fit_pair_test (the gpu::fake harness) 12; the card verification the sites owe is enumerated for the manager (the report's "GPU work owed to the manager", per site) |
| 5 | The CUDA sm_75 build | done (reported) and re-verified first-hand here: fresh configure (Ninja, Release, SAGUARO_ENABLE_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=75, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`) rc 0 + build rc 0, 236 targets, 0 errors / 0 FAILED, `saguaro-qfn` linked (scratch/review_build_cuda), generate.cpp compiled with 0 warnings (scratch/review_cuda_build.log) |
| 6 | The HIP syntax check (the brief's command) | done (reported) and re-verified first-hand here: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - src/ 101 of 101, engines/qfn 82 of 82 clean for gfx1201, 0 FAIL (scratch/review_hip_check.log) |
| 7 | The grep: no 'ram'/'vram' finish word left in engines/qfn or serve | done, re-verified first-hand (the finish-word greps rc 1 over engines/qfn; the remaining ram/vram words are not finish words - the ple_io option's mode, the checkpoint source's labels/figures, the driver's memory-figure key, and the BADM admission marker / D-053 last resort, whose marker retirement belongs to p3-delete-qe-refusals per the report's lineage; the driver's last resort is D-053's own site and the plan keeps it) |
| 8 | REPORT-p3-refusals-row6.md with "Rules checked" (CTX-1, D-053, D-054) and the card check it owes | done (`df9d92c13`: the "Rules checked" section - CTX-1, D-053, D-054, plus CTX-2 - and the "GPU work owed to the manager" section listing the CB2 checks per site, the hold's pace / launch-clear under pressure, and the BWAIT -1 heartbeat) |
| 9 | Named paths, plain messages, no attribution lines, no push | done (three commits, each named-path: `e783e6715` generate.cpp + tools/test_grow_or_wait.py; `2fbbbdf29` serve/qfn_engine.py; `df9d92c13` REPORT-p3-refusals-row6.md - verified per commit; no Co-Authored-By / Claude-Session / Assisted-by lines, grep rc 1; no upstream tracking on the branch) |

Nothing in the table is outstanding: no required item is absent, and item 4's deviation is the tree's own
structure (the plan's binding ref records it), disclosed by the coder, with the per-site tests, the mechanism
harnesses and the owed card checks all landed.

Rules checked: CTX-1, D-053, D-054 (the plan names the three; the report also checked CTX-2. plans/arch-next/SPEC-saguaro.md is absent from this worktree - the rule ids are the plan's own, and each rule's surface was verified directly in the tree: CTX-1 at the four holds and grow_wait_test's CTX-1 pins, D-053 at the driver's untouched _leave_slot bound serve/qfn_engine.py:3130-3150, D-054 at the kept named-error ends - nonfinite, ERR - with no abort added at any site).

## Verification run here (CPU only; one module at a time; logs/binaries under scratch/)

- tools/test_grow_or_wait.py - 12 OK (re-run; matches the report).
- grow_wait_test, grow_path_test, pause_path_test, slot_fit_pair_test - compiled fresh from the tree
  (scratch/review_bin/, g++ 14.2 -std=c++20, the root CMakeLists.txt's include sets) and run one at a time:
  all passed / 49 / 86 / 12 checks (match the report's figures).
- The CUDA sm_75 build and the HIP syntax check - fresh, first-hand, both clean (above; rows 5-6).
- The grep post-condition and every cited line number - first-hand (above).
- The four serve modules the coder ran beyond the plan's list (test_qfn_vram_finish, test_vram_refusal,
  test_delete_qe_refusals, test_batch_admit_fallback): not plan-named run modules, so not re-run here; the
  driver diff was verified statically against what they pin (above).

## GPU work owed to the manager (listed, never run here - the cards serve other work)

The report's "GPU work owed to the manager" section stands as written: each hold's runtime behaviour needs a
card (CB2) - site 1's hold/retry/answer and the sticky exit; site 2's re-stage pace, the launch-clear and the
re-run's row-idempotence under real pressure; sites 3/4's hold, retry and stop-end; the no-busy-spin /
no-stuck-hold check; and the `BWAIT -1` heartbeat reaching the driver on a real solo request. This review ran
no GPU code and started no engine; `saguaro-qfn` is linked, never executed.

## The report's open questions (manager items, disclosed by the coder - not FIX-FIRST grounds)

1. `BWAIT -1` as the main context's wait (accept, or a slot-less wire form) - the code's behaviour verified
   harmless (N3 above); the protocol decision is the manager's.
2. The read hold's structural case (a loan genuinely too short holds until the backing grows or the client's
   deadline ends it) - CTX-1's trade as the plan writes it; a read-path viability bound would be a D-053
   scope call.
3. `SAGUARO_TEST_YARN_REFUSE` now holds instead of ending - flagged so a future card test expecting an end
   expects a hold; the only in-tree references are the name-only catalogs (tools/test_repeatable_switches.py:
   715, serve/env_switches.py:1853 - verified) and the updated pin.

## Process

No GPU, no engine run, no engine binary started, no `nvidia-smi`, no CUDA/HIP test binary. The plan-named
harnesses only, one at a time; the two toolchain paths and nvcc are the brief's own named commands. Relative
paths only; worktree-contained; scratch under scratch/ (the build dirs, logs, the compiled test binaries under
scratch/review_bin/). No `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked.
REVIEW-RESULT.md is the only file written and committed (named-path add -f per the house pattern); no code,
plan, report, test or config edited. tools/review_lint.py OK.