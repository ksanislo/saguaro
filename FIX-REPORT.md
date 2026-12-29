# FIX-REPORT-read-beside-chunk-145: the review's FIX-FIRST and nits, fixed

Verdict addressed: FIX-FIRST (one blocking finding F1, nits F2-F3, observation F4).

Read against REVIEW-RESULT.md (the review of `50c222fd6d..723fd1fbe3` plus the manager's 12-28 addendum, marked
MUST for 1.4.4). Three commits: `9989adbc1f` (F3 + the toy half of F1's investigation), `11a3165087` (F2's
citations), `af08b464d7` (F1's body). No code path changed by the fix pass except the toy test; the switch itself
(the branch's step 2) is untouched - as the review found, it behaves as the plan's items 1-2 require.

## F1 - FIX-FIRST (the addendum's missing item; the misquoted Inkling baseline) - FIXED

What the review found: the report presented 5.9 s as the measured Inkling 4096-chunk wait (it is the 2048-era
number - PLAN:18: 16.8 s with 4096, was 5.9 with 2048; 8.2 tok/s, was 14.7), never mentioned 16.8 s / 8.2 tok/s,
its step-3 model's worst case (a whole chunk, 11.7 s) could not explain the measured 16.8 s, the addendum's
"find out why" was not done, the card commands graded against the wrong baseline, and the 9070 XT case was
unmodelled. What changed (commit `af08b464d7`, REPORT only):

- **The baseline corrected everywhere** (header, measured facts, the step-3 table, the throughput section, the card
  commands): the addendum's figures - 16.8 s first word / 8.2 tok/s on the ik2-room-144 build's 4096-token chunks
  (24.4K: 61.8 s, ~395 tok/s, a chunk of about 10 s); 5.9 s / 14.7 tok/s carried only as the 2048-era numbers.
- **The addendum's "find out why" is done** - new step-3 section "Why 16.8 s is more than one chunk". The finding,
  traced in code and git, then reproduced by the toy (F3's case):
  - The measured build (the ik2-room-144 merge state) had **no host ordering for ik2**: `reads_yield` - the
    declaration that makes the host sort the reading rows so a late short prompt goes ahead of the long read's rest
    - came from host-late-prompt-144 (`035354be0f`, 12-28 19:31), which is **not** an ancestor of the ik2-room-144
    tip (`6ff8ee74e7`, 22:44; its `ik2_model.hpp` carries no `reads_yield` - verified with `git merge-base` and
    `git show`). This branch's base (`50c222fd6d`) does carry it.
  - Without the ordering the 16.8 s follows step by step: a request arriving mid-step is seen at the NEXT step's
    drain (`host_loop.cpp:507-508`); at that step `admit()` (:394) runs before `read_rows()` (:399), but the
    `read_order_` sort (:445-457) runs only `if (decoding() || m_.reads_yield())` - neither holds - so the rows
    stay in ROW order (the long read's row 0 before the chat's row 1), and the loop does not return between
    reading rows (:496 needs `reads_yield`): the long read's next WHOLE 4096-token chunk runs before the chat's
    read. The chat's first token is emitted at the end of its own read (`read_ended` - the first token comes from
    the read's last logits), so its first word lands at the end of the chunk AFTER next: the wait = the remainder
    of the chunk under way PLUS one whole chunk = two chunk times minus the 2 s sent in - "more than one chunk of
    about 10 s" precisely because the prompt went in at the chunk after next (16.8 s puts the pure chunk at ~9.4 s;
    the 61.8 s run average carries the read's own answer and per-chunk overhead beyond the six chunks).
  - The chunk under way cannot be cut short on Inkling: the engine reads only its stop flag between passes
    (`ik2_hosted_call.hpp:103-114`), and `ReadCtx::yield` is deliberately NOT wired into ik2 - a call ended with
    done 0 would be read as a cancel (`ik2_model.hpp:52-59`, host-late-prompt-144). Contrast Ling: its engine
    reads the yield at block boundaries with a one-block guard (`ling_host_seam.hpp:47-51`), so a Ling read CAN be
    cut - its measured 3.94 s is under one 6.6 s chunk, Inkling's runs the whole remainder.
  - With the base's ordering the same case goes in at the next chunk's end - the addendum's requirement - pinned
    by `late_prompt_case` (the short one's read is the next call, `order[0] == 1`).
- **The step-3 model re-graded:** the Inkling switch-off row split into the measured build (remainder + one whole
  chunk: measured 16.8 s) and this branch (the ordering on: 5.2 / 10.4 s); the switch-on rows moved to the
  addendum's ~395 tok/s (1024-token chunks ~2.6 s; 1.3 / 2.6 s); the model's "remainder of the current chunk"
  premise now states its ordering condition; the total-read-time table's Inkling column re-based (~75 s at
  ~395 tok/s, percentages recomputed).
- **The card commands re-graded against the corrected baselines** (Inkling 16.8 s / 8.2 tok/s; 9070 XT 2.9 s /
  16 tok/s; Ling 3.94 s / 15.1 tok/s): Arm A Ling reproduces the log; Arm A Inkling - the base's ordering puts the
  chat at the end of the chunk under way (~8.4 s at a 2 s-in send, inside one chunk; ~16.8 s would mean the build
  predates the ordering - rebuild before grading Arm B); Arm B's first-word expectations corrected for the
  full-chunk-while-nobody-is-there rule (the first chat waits the whole first chunk's remainder in BOTH arms - the
  chunk under way started before the chat; the switch's own marks are the sized chunks after the arrival: a chat
  sent during a sized chunk ~1.7-2.5 s Ling / ~1.3-2 s Inkling, a running answer's stall ~3.3 / ~2.6 s); keep/drop
  graded against the corrected baselines with a grading note (the ordering alone brings the first chat inside one
  chunk; grade the switch on its own marks, the baseline-relative drop as the headline).
- **The 9070 XT arm added** (card commands item 5): the addendum's case (PLAN:19 - 2.9 s and 16 tok/s beside a
  ~950 tok/s read); the switch is host code (`runtime/sched`), card-independent, so the same rule (and the same
  ordering) applies on gfx1201 - the arm is listed with its Arm A / Arm B expectations and the HIP build line.
- The throughput section now carries Inkling's baseline: 8.2 tok/s beside the 4096-chunk read (14.7 with 2048 -
  the drop tracks the chunk doubling, fewer windows per read-second, not this switch).

No code change was owed by F1 (the review says so: the switch behaves as the plan requires; what was missing was
the investigation and the baseline) - the only code in the fix pass is F3's toy case.

## F2 - nits (report citations) - FIXED (commit `11a3165087`)

- `batch_read.hpp`'s gate comment cited at ":44-56" -> ":31-38" (verified: the comment spans :31-38); the named
  constants cited at ":51-53" -> ":39-41"; the beside floor cited at ":52" (two places) -> ":40" (`kBesideChunkFloor`).
  The quoted text was verbatim-accurate; only the citations moved.
- qfn's `read_turn_least` override: the report cited it as the family's; it is Metal-only
  (`qfn_host_engine.cpp:263-266`, `#if defined(SAGUARO_GPU_METAL)`) - on CUDA qfn takes Model's default 1024
  (`model.hpp:582`). Fixed in the step-1 prose, the family table's qfn row, and the paragraph after it; the
  no-behaviour-impact note the review gave is stated too (qfn's `beside_least` stays the host's 512 - the
  `host_main.cpp:1298` wiring is turn families && `!reads_beside()` only, verified at the line).

## F3 - nit (test coverage nuance) - FIXED (commit `9989adbc1f`)

`read_wait_cases` gains the fifth shape - the addendum's exact one: the short prompt submitted AFTER the read has
begun (the long read's first chunk done, then the chat), on a family that declares no `reads_yield` - as the
measured build's ik2 did. Pinned both seats (values observed, not guessed): switch off the read already under way
keeps whole chunks `1024 2047 2048`; on, the chunk that starts after the arrival is sized by time `1024 1792 2047
2048` (768 = 0.853 tok/ms x 1000 ms, rounded to 256; `read_hold_ms = 1200`) - item 2's "also when the read has
already begun" (`host_loop.cpp:511`'s per-chunk consult). The short one's first read call follows TWO of the long
read's chunk ends both ways - the row order, the 16.8 s shape (the sort that puts the short one first is
host-late-prompt-144's, already pinned by `late_prompt_case`). The case also serves F1's investigation as the toy
reproduction the review asked for. `max_cells` 4096 for the case (the 2048-token read and the short prompt stand
in the store at once); `host_loop_test` OK on both seats, the whole suite, no regression; the new case's pins are
the observed values.

## F4 - observation - NOT changed (recorded, as the review says)

The two-concurrent-reads chunk sizing (`reading_rows > 1` counts as "somebody", `host_loop.cpp:509-511`) and the
lone-first ordering path are consistent with the plan's own test shapes and the lone-read guarantee (pinned by the
"both gone" case and `read_ready`'s lone max). No defect, no change; the card run reads the two-reads arm's
boundaries as intended.

## Builds and checks in this fix pass (no GPU of any kind)

- CPU: `host_loop_test` (the plan's named toy module) rebuilt and run in full, both seats - exit 0, the ten
  `[read-wait]` lines (five shapes x two seats) confirm the shapes (logs `scratch/fix-build-host_loop_test-145.log`,
  `scratch/fix-host_loop_test-145.log`). The build is clean: rc 0, no warning in the changed file (the first
  build's two `-Wmaybe-uninitialized` on the new case's counters were fixed by initialising them; the full-build
  warning set - engine_server.cpp:52, store.cpp:1441 - is pre-existing and in files the fix pass does not touch).
- CUDA (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `scratch/build-cuda-145`): the changed
  target `host_loop_test` (the fix pass touches only its test source) recompiled and relinked - rc 0, zero
  warnings/errors (log `scratch/fix-cuda-build-host_loop_test-145.log`). Not run here: it links the CUDA runtime;
  the CPU seat's run above is the test of record.
- HIP: **no HIP check owed by this fix pass** - the only changed source is `app/model_host/tests/host_loop_test.cpp`,
  a test source with no entry in the tool's `compile_commands.json` (its configure runs `MAYA_BUILD_TESTS=OFF`) and
  no HIP part; `host_loop.cpp` / `host_main.cpp` / the changed headers are untouched by the fix pass, so the
  branch's earlier `-fsyntax-only` result (2 of 2 clean for gfx1201, `scratch/hip-145`) stands as it was. The
  full 668-file sweep was not run (the integration runs it once).
- `python3 tools/check_env_ban.py` - 3204 reads, all in the allowlist (the fix pass adds no env read);
  `python3 tools/gen_env_switch_table.py --check` - exit 0. (`tools/review_lint.py` is the REVIEW-RESULT lint -
  the review ran it on its own file; a FIX-REPORT carries no verdict/conformance table of its own, the historic
  FIX-REPORTs' shape this one follows.)
- `serve/qfn_engine.py` and the whole `serve/` tree untouched; `models/ik2/ik2_spec.hpp` untouched (the plan's
  constraint); D-069: no decision by a card's product name in any code - the P40 / 9070 XT mentions are measurement
  context in the report's prose only.

## GPU tests left to the manager (none run here - the cards serve other work)

1. P40 (sm_61, `python3 tools/build.py --backend cuda --arch 61 <build dir>`), Ling pack over the
   `ref/p40-ling-parallel2.txt` schedule: Arm A (switch off) reproduces the log - read first word ~91.7 s, chat
   first word ~3.9 s, ~15 tok/s beside; Arm B (`SAGUARO_HOST_READ_WAIT_CHUNK=1`) per the corrected REPORT commands
   (the first chat waits the whole first chunk's remainder in both arms; the switch's marks: a chat during a sized
   chunk ~1.7-2.5 s, a running answer's stall ~3.3 vs ~6.6 s, the read's total inside +1.5%, ~15 tok/s holds).
2. Inkling (ik2 pack) arm, P40 - the addendum's case, against the CORRECTED baseline (16.8 s / 8.2 tok/s, not
   5.9 / ~15): Arm A on this branch - the base's ordering puts the chat at the end of the chunk under way (~8.4 s
   at a 2 s-in send, inside one chunk; ~16.8 s would mean the build predates host-late-prompt-144 - rebuild);
   Arm B's sized chunks after the arrival (~2.6 s) and the keep/drop relative to 16.8 / 8.2.
3. RX 9070 XT (gfx1201) arm - the addendum's 2.9 s / 16 tok/s beside a ~950 tok/s read (PLAN:19): switch off vs
   on, the same rule (the switch is card-independent host code); build `--backend hip --arch gfx1201`.
4. In every arm, a lone-read run first: the read's first word must not move at all (the plan's lone-read
   guarantee; the CPU test pins it, the card confirms the per-chunk fixed cost `c`).
5. The per-chunk timing lines in arm A (Inkling) pin the pure chunk time and which chunk the chat's first word
   lands at - the card-side confirmation of the "find out why" (16.8 s = remainder + one whole chunk on a
   pre-ordering build; within one chunk on this branch's).

## Rules and scope

No BLOCKED.md: every ground was fixable in the worktree (the report's numbers, the code-mechanism investigation,
the toy). No sub-agents; worktree-contained (every log under `scratch/`); relative paths only; no `cd`, no
`git stash`, no `pkill -f`/`pgrep -f`; the plan's named test module run one at a time, CPU-only; no GPU test
binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`
(named paths only, `-f` for the REPORT/FIX-REPORT files the shared git-dir exclude carries - the branch's standing
pattern); nothing pushed (the manager's job).