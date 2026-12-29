# REVIEW-RESULT-read-beside-chunk-145 (re-review after the FIX-FIRST)

VERDICT: MERGE

Re-review of `git diff 50c222fd6d..HEAD` after the prior FIX-FIRST (362106bf1d). The fix pass is four commits:
`9989adbc1f` (F3 + the toy half of F1), `11a3165087` (F2 citations), `af08b464d7` (F1 body, REPORT only),
`bd20f6da6a` (FIX-REPORT). The non-test code is byte-identical to the state the prior review already verified
(`git diff 723fd1fbe3..HEAD -- runtime/ include/ app/model_host/host_main.cpp .../toy_family.*` is empty); the only
code the fix pass touched is the test file `app/model_host/tests/host_loop_test.cpp` (additive: a fifth
`read_wait_cases` shape, no existing case altered, no assertion weakened). The prior FIX-FIRST ground - the binding
12-28 addendum's "find out why" item and the misquoted Inkling baseline - is now done and verified here. No new
finding; no required item outstanding; the switch is off-by-default with one load line. MERGE.

## The prior findings, fixed and re-verified

### F1 (FIX-FIRST: the addendum's "find out why"; the misquoted Inkling baseline) - FIXED

- **Baseline corrected everywhere** (REPORT header :8-14, measured facts :268-272, the step-3 table :285-286, the
  throughput section :369-370, the card commands :378-380/:385-391): the addendum's figures - 16.8 s first word /
  8.2 tok/s on the ik2-room-144 build's 4096-token chunks; 5.9 s / 14.7 tok/s carried only as the 2048-era numbers.
  The report no longer presents 5.9 s as the 4096 measurement (the prior review's grep finding is gone).
- **The "find out why" is done** (REPORT:299-343, "Why 16.8 s is more than one chunk") and I re-verified every leg:
  - git: `035354be0f` (host-late-prompt-144, the `reads_yield` declaration) is **not** an ancestor of `6ff8ee74e7`
    (the ik2-room-144 tip) - `git merge-base --is-ancestor` says no; `git show 6ff8ee74e7:models/ik2/ik2_model.hpp`
    carries **no** `reads_yield` (grep rc 1); this branch's base `50c222fd6d` **does** (`ik2_model.hpp:59`). The
    measured build therefore had no host ordering for ik2 - the report's premise, confirmed.
  - code at HEAD: `admit()` (:394) before `read_rows()` (:399); the `read_order_` sort (:445) runs only
    `if (decoding() || m_.reads_yield())` - neither holds for the measured build; the loop does not return between
    reading rows (:496 needs `reads_yield`); a mid-step arrival is seen at the next step's drain (:507-508); the
    per-chunk consult is :511 and the whole chunk when nobody is there :512. The engine reads only its stop flag
    between passes (`src/ik2/ik2_hosted_call.hpp` `in_passes` :106-114); `ReadCtx::yield` is deliberately not wired
    into ik2 - done 0 reads as a cancel (`ik2_model.hpp:52-59`); contrast Ling, which cuts at block boundaries with a
    one-block guard (`src/ling/ling_host_seam.hpp` `ReadFeed::feed` :50-51, `blk > 0`). The first token is emitted at
    the end of its own read (`host_loop.cpp:1213`, "the first token from the read's last logits"). The ordering that
    fixes the shape is pinned by `late_prompt_case` (`host_loop_test.cpp:2768`, `order[0] == 1`).
  - arithmetic: wait = remainder + one whole chunk = two chunk times minus the 2 s sent in; 16.8 = 2 x 9.4 - 2 puts
    the pure chunk at ~9.4 s, and the run's 24.4K/61.8 s (~395 tok/s) gives a 4096 chunk of ~10.4 s - the excess over
    the pure chunk is the read's own answer and per-chunk overhead across the ~6 chunks. Consistent.
  - toy: the fifth `read_wait_cases` shape reproduces the measured no-ordering shape (below).
- **The step-3 model is re-graded** (REPORT:282-297): the Inkling switch-off row splits into the measured build
  (remainder + one whole chunk, 16.8 s) and this branch (ordering on: 5.2 / 10.4 s); the switch-on rows at the
  addendum's ~395 tok/s (1024 ~ 2.6 s; 1.3 / 2.6 s); the total-read-time table's Inkling column re-based (~75 s,
  +14/+21 boundaries, the c table +0.4/+1.1/+2.1 s). I recomputed every figure: 2048@310 = 6.6 s, 1024@310 = 3.3 s,
  1024@395 = 2.6 s, 29565/1024 ~ 29 chunks, the c percentages, the 9070 XT 4096@950 = 4.3 s and 1024 ~ 1.1 s - all
  check out.
- **The card commands are re-graded** against the corrected baselines (Inkling 16.8/8.2, 9070 XT 2.9/16, Ling
  3.94/15.1) with a grading note (the ordering alone brings the first chat inside one chunk; grade the switch on its
  own marks), and **the RX 9070 XT arm is added** (card commands item 5: the addendum's case, the switch is
  card-independent host code, the same rule and ordering on gfx1201, the HIP build line).

### F2 (nits: report citations) - FIXED

- `batch_read.hpp`'s gate comment now cited at :31-38 (verified: the comment spans :31-38), the named constants at
  :39-41, the beside floor at :40 (`kBesideChunkFloor`) - REPORT:21/:31/:109.
- qfn's `read_turn_least` override now marked Metal-only (`qfn_host_engine.cpp:263-266`,
  `#if defined(SAGUARO_GPU_METAL)`); on CUDA qfn takes Model's default 1024 (`model.hpp:582`), and its `beside_least`
  stays the host's 512 - the `host_main.cpp:1298` wiring is turn families && `!reads_beside()` only (verified at the
  line). REPORT:111-113/:172/:182-186.

### F3 (nit: no toy case with the waiter arriving mid-read) - FIXED

`read_wait_cases` gains the fifth shape (`host_loop_test.cpp:4257-4304`): the short prompt is submitted AFTER the
long read's first chunk is done, on a family that declares no `reads_yield` - as the measured build's ik2 did. Pinned
both seats, values observed not guessed: switch off the read already under way keeps whole chunks `1024 2047 2048`;
on, the chunk that starts after the arrival is sized by time `1024 1792 2047 2048` (768 = 0.853 tok/ms x 1000 ms,
rounded to 256; `read_hold_ms = 1200`); the short one's first read call follows TWO of the long read's chunk ends both
ways (`off_ends == 2 && on_ends == 2`) - the row order, the 16.8 s shape. `max_cells` 4096 for the case. I ran the
module: the fifth shape prints exactly these values on both seats (below). This is the addendum's exact shape and the
toy reproduction F1's investigation asked for.

### F4 (observation) - not changed, as the review records it

The two-concurrent-reads chunk sizing and the lone-first ordering path are consistent with the plan's own test shapes
and the lone-read guarantee; recorded, not a defect. No change owed.

## Verified clean here (my own runs, no GPU of any kind)

- **host_loop_test** (the plan's named toy module) rebuilt (up to date) and run in full, both seats: `host_loop_test:
  OK`, rc 0, 0 FAIL lines, ten `[read-wait]` lines (five shapes x two seats). The fifth shape prints `1024 2047 2048
  -> 1024 1792 2047 2048 ; its first read call follows 2/2 of the long read's chunk ends` on both seats - matching
  the report and the FIX-REPORT. Log `scratch/review2-host_loop_test-145.log`.
- **CUDA** (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 75, `-j 6`, `scratch/build-cuda-145`): I
  touched the seven branch-changed sources/headers and rebuilt the changed targets `host_loop_test` (saguaro_host +
  toy_family) and `ling_model` (ling_host.cu over the new vtable) - 12/12, rc 0, only the two pre-existing warnings
  (engine_server.cpp:52, store.cpp:1441), none in a changed file. Log `scratch/review2-cuda-build-145.log`.
- **HIP syntax** (gfx1201): re-ran `-fsyntax-only` through the tool's one-time database (`scratch/hip-145`,
  `tools/hip_syntax_check.py` with --rocm rocm-7.1-syntax --ggml llama.cpp-3cf03257) on exactly the branch-changed
  sources - `host_loop.cpp` and `host_main.cpp`, **2 of 2 clean**. The changed headers (model.hpp, host_loop.hpp)
  ride through them; the test sources have no entry (the configure runs MAYA_BUILD_TESTS=OFF); no model target's HIP
  part was touched. The full 668-file sweep was not run (the integration runs it once). Log
  `scratch/review2-hip_changed-145.log`. (The fix pass itself touched no HIP-compiled source - the coder's
  "no HIP check owed by this fix pass" holds - but the branch diff does, so I ran it.)
- **env tooling**: `tools/check_env_ban.py` - 3204 reads, all in the allowlist (2350 pairs);
  `tools/gen_env_switch_table.py --check` - rc 0. (`app/` needs no `env_reads_allow`/SETTINGS row - the
  SAGUARO_HOST_READ_JOIN precedent.)
- **Switch OFF is the old path byte for byte** (verified in the prior review; the code is unchanged since): the
  hoisted `reading_rows` count has the same predicate as the old inline count, and the off path falls through to the
  untouched code (`host_loop.cpp:511-517`). No test changed from answered to refused/fails; no weakened assertion -
  the fix-pass diff is additive.
- **Locks/threads/stdout**: no locks or threads added; `read_chunk()`/`read_wait_chunk()` are const, lock-free,
  loop-thread only; one load line at startup (`host_main.cpp:1338-1342`), before the loop; off by default
  (`host_loop.hpp:94`).
- **Generated files / scope**: `serve/qfn_engine.py` and the whole `serve/` tree untouched; `models/ik2/ik2_spec.hpp`
  untouched (the plan's constraint); no paths outside the repo, no secrets in the diff. **D-069**: no decision by a
  card's product name in any code - P40/9070 appear only as measurement context in comments and report prose, no
  card-name branch.

## Plan conformance

| item | status |
|---|---|
| PLAN 1 - the saguaro-qfn reference quoted (chunk beside answers, slices, time target) + what the host has, family by family | done (67cb070ea5); citations re-verified, the two line drifts corrected (11a3165087) |
| PLAN 2 - the host sizes a read's next chunk by TIME when somebody waits or answers: ~1 s named constant, never below the family's smallest good chunk, whole chunk when nobody, shared code, family declares sizes, lone read keeps its speed | done (cf0047a985); code verified (host_loop.cpp:500-533, model.hpp:583-588, host_loop.hpp:48-57/:94), switch off = old path byte for byte |
| PLAN 3 - the answers beside it in a small model with the P40's figures + the card commands; behind a switch, off until measured | done (723fd1fbe3), re-graded against the corrected baseline (af08b464d7); every figure recomputed here |
| CPU tests with the toy: a waiting prompt, a running answer, both gone, two long reads at once | done - `read_wait_cases` (host_loop_test.cpp:4177-4306), both seats; I ran the whole module: rc 0, OK |
| REPORT-read-beside-chunk-145.md + card commands | done (REPORT committed, re-graded); the card commands now grade against the corrected baselines with the 9070 XT arm |
| Addendum (12-28, MUST): the full chunk while nobody else is there | done - host_loop.cpp:512 + the "both gone" test |
| Addendum: the short one from the moment somebody waits or answers, also when the read has already begun | done - per-chunk consult (host_loop.cpp:511); "already begun" pinned by the fifth toy case (9989adbc1f), I ran it |
| Addendum: the waiting prompt goes in at the next chunk's end, not the one after (16.8 s > one ~10 s chunk: find out why) | done (af08b464d7) - the mechanism traced in code and git (verified here), the toy reproduces the shape, `late_prompt_case` pins the ordering |
| Addendum: the RX 9070 XT case (2.9 s / 16 tok/s beside a ~950 tok/s read) | done - card commands item 5, the switch is card-independent host code, the same rule on gfx1201 |
| ik2_spec.hpp not touched; the report says what ik2 needs | done (REPORT:211-213: only a `read_chunk_least()` number if its smallest good chunk is above the host's floors) |
| ref/RULES.md: own switch, OFF until measured, one load line; env tooling; commit per piece; no push | done - off by default, one line (host_main.cpp:1338-1342), check_env_ban + gen_env_switch_table pass, commits per piece, nothing pushed |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from the worktree and its git history -
verified; ref/RULES.md's own items checked above). review_lint: OK.

## GPU tests left to the manager (none run here - the cards serve other work)

1. P40 (sm_61, `python3 tools/build.py --backend cuda --arch 61 <build dir>`), Ling pack over the
   `ref/p40-ling-parallel2.txt` schedule: Arm A (switch off) reproduces the log - read first word ~91.7 s, chat first
   word ~3.9 s, ~15 tok/s beside; Arm B (`SAGUARO_HOST_READ_WAIT_CHUNK=1`) per the corrected REPORT commands (the
   first chat waits the whole first chunk's remainder in both arms; the switch's marks: a chat during a sized chunk
   ~1.7-2.5 s, a running answer's stall ~3.3 vs ~6.6 s, the read's total inside +1.5%, ~15 tok/s holds).
2. Inkling (ik2 pack) arm, P40 - against the CORRECTED baseline (16.8 s / 8.2 tok/s, not 5.9 / ~15): Arm A on this
   branch - the base's ordering puts the chat at the end of the chunk under way (~8.4 s at a 2 s-in send, inside one
   chunk; ~16.8 s would mean the build predates host-late-prompt-144 - rebuild before grading Arm B); Arm B's sized
   chunks after the arrival (~2.6 s) and the keep/drop relative to 16.8 / 8.2. Note for the build: this branch's base
   does not carry ik2-room-144 (its tip 6ff8ee74e7 is not an ancestor), so a bare build of this branch reads ik2 in
   2048-token chunks; the ~10.4 s-chunk expectations are for the ik2-room-144 build the addendum measured on.
3. RX 9070 XT (gfx1201) arm - the addendum's 2.9 s / 16 tok/s beside a ~950 tok/s read (PLAN:19): switch off vs on,
   the same rule (the switch is card-independent host code); build `--backend hip --arch gfx1201`.
4. In every arm, a lone-read run first: the read's first word must not move at all (the plan's lone-read guarantee;
   the CPU test pins it, the card confirms the per-chunk fixed cost `c`).
5. The per-chunk timing lines in arm A (Inkling) pin the pure chunk time and which chunk the chat's first word lands
   at - the card-side confirmation of the "find out why" (16.8 s = remainder + one whole chunk on a pre-ordering
   build; within one chunk on this branch's).

No BLOCKED.md: every ground in the prior FIX-FIRST was one the coder could fix in the worktree (the report's numbers,
the code-mechanism investigation, the toy), and it is done. Pushing remains the manager's job; the commits on the
local branch satisfy the plan's steps. REVIEW-RESULT.md is the only file I wrote and commit (named-path `-f` past the
shared git-dir exclude, the standing pattern); no code edited; worktree-contained (every log under `scratch/`);
relative paths only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the plan's named test module
run one at a time, CPU-only; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; no
Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed.