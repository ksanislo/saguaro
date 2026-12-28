VERDICT: MERGE-WITH-NITS

# Review mm3-dspark-144 - MiniMax-M3.1-Flash's DSpark draft on the model host (unit 5)

Read-only review of `git diff f8fcaafb0d3e5c46d712d08a5df0601cfad259b9..HEAD` (3 commits: the engine's ring
leaving its allocation 6e49caccee, the family's declaration / the drafter seat / the guard / the tests
3807803fd9, the design-state update 11bed31ec0's successor c12611d075) against PLAN-mm3-dspark-144.md,
REPORT-mm3-dspark-144.md, docs/design/MM3-ON-HOST.md's unit 5, and ref/RULES.md (the plan's binding ref).
Every check below was re-run by me at HEAD or re-derived from the tree, CPU-only and compile-only, one at a
time; logs under scratch/. Nothing touched a card, no engine was started, no GPU test binary was run.

## Findings

### High / Medium

None in the code. The port is a real one: `Mm3Drafter` (models/mm3/mm3_runtime.cpp:41-104) is a
`spec::ModelDrafter` over the engine's `draft()`/`forward()` the way Glimmer's and NemoChonk's are, the
ring is one fixed state part the shared store moves, the old program's DSpark loop is neither called nor
wrapped, and the feature-OFF paths are unchanged (verified below, piece by piece). The plan's required items
are all done (the table). One process finding, N1, needs a manager action at merge time.

### Nits

- N1 (process - ref/RULES.md's 12-28 line, violated; a manager action): REPORT-mm3-dspark-144.md is
  COMMITTED into the branch's tree (c12611d075 adds it, 125 lines). ref/RULES.md - which PLAN:2 binds -
  says, added 12-28: "REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the
  branch's tree." The previous branch followed this: REPORT-mm3-pictures-144.md is untracked here (not in
  `git ls-files`, no commit carries it), and history shows merged branches' reports get cleaned out
  (5f30b8abd2 "Remove the merged branches' task reports from the root"). The code is unaffected and every
  plan item is done, so this is not FIX-FIRST under the brief's two grounds - but the file should come out
  of the tree before the merge (`git rm --cached REPORT-mm3-dspark-144.md` + a commit), which is the
  manager's call at push time. The report's content itself is what the plan asked for (done / not done
  honest, the booked memory, the exact card commands, the known gaps).
- N2 (report accuracy): REPORT:63-64 says the CUDA build was "all built clean - only the pre-existing
  `mm3_os.hpp` volatile warning." My rebuild (-j 6, nvcc 13.1, sm_80, the four targets) also shows one
  more pre-existing warning: src/mm3/mm3_tp.cu:1342, #225-D "the format string ends before this argument"
  (a stray trailing `(size_t) 0` past the format's 20 specifiers - benign, the line last changed by
  "Saguaro 1.4.0", outside this diff). Both warnings are pre-existing; the report's claim is just not
  quite complete.

### Observations

- O1 (for the card run, no action now): with `external_ring`, `Impl::propose` skips the valid-run
  truncation (src/mm3/mm3_dspark.cu:492-501 - the `if (!ext_ring)` guard keeps the old branch verbatim),
  on the reasoning that the ring moves whole so the full window is always valid. On the host's paths the
  run always starts at 0 (a prompt is fed from position 0; checkpoints and roots land at the prompt's end;
  `rewind` is 0, so a rollback past the reply start rebuilds - the report's own known gap, REPORT:83-85),
  so the skipped branch (fill_from > 0) is unreachable here; and even if it were reached, the target
  verifies every draft, so the output invariants hold and only the acceptance rate could drop. The card
  test's draft-quality figures (REPORT:112-115) would show it.
- O2 (follow-up, D-010): `Mm3Drafter::propose` writes the markov confidence into `out.q`
  (models/mm3/mm3_runtime.cpp:84-87); Glimmer's dflash writes the draft's actual probability
  (models/glimmer/glm_model.cpp:456). Harmless today - mm3's chain is greedy (`Model::draft` passes
  `sa` null, src/mm3/mm3_model.cu:5712), the host verifies as point masses
  (runtime/sched/src/host_loop.cpp:1225-1230), and `width_by_cost()` false means the width controller
  never consumes q (app/model_host/host_main.cpp:1219) - but a sampling drafter follow-up must pass the
  real q, as model.hpp:415 says.
- O3 (stricter, old path included): `Impl::load` now refuses a draft whose ring geometry will not fill
  (src/mm3/mm3_dspark.cu:294-297 - `draft_ring_fill` false on a missing layer / KV head / head dim /
  window), where the old code proceeded with a degenerate ring (e.g. a pack declaring
  `dspark.dflash.sliding_window 0`: the old ring was 0 + 64, the new shared `draft_ring_rows` gives 64
  and the load refuses by name). No real pack carries that (the figure is 4096), and refusing is the
  safer reading of "a drafter error never ends an answer" - noted because it is a behaviour change on
  saguaro-mm3's own path for a malformed pack only.

## What I re-ran or re-derived (all CPU-only / compile-only)

- The plan's test module: `mm3_spec_test` (built in the CUDA configure below, CPU-only target) -
  **187 checks, 0 failed**, the report's count exactly (159 at the base + `test_dspark`'s 28).
- The plan's fail-without-change proof, re-run myself: a scratch copy of HEAD (rsync, no .git) with the
  ring declaration in `describe()` disabled (`if (have_ring)` -> `if (false && have_ring)`,
  models/mm3/mm3_spec.hpp:299), reconfigured (MAYA_BUILD_TESTS=ON) and rebuilt: **165 checks, 2 failed** -
  `rp != nullptr` and the part's name at models/mm3/tests/mm3_spec_test.cpp:540-541, **exit 1** - exactly
  what REPORT:59-62 claims. The new checks really exercise the change.
- CUDA (the harness's rule - only the targets the change touches, at most 6 jobs): the existing
  scratch/build-cuda configure (nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc, `CMAKE_CUDA_ARCHITECTURES=80`,
  `SAGUARO_HOST_MM3=ON`, Release) with the four changed files touched to force recompile: `mm3_engine`
  (mm3_dspark.cu, mm3_model.cu, mm3_tp.cu), `mm3_model` (mm3_runtime.cpp), `mm3_spec_test`, `saguaro-model`
  - **rc 0**, the only warnings the pre-existing mm3_os.hpp:156 volatile one and the pre-existing
  mm3_tp.cu:1342 (N2).
- HIP (the harness's rule - only the changed files, -fsyntax-only through compile_commands.json, no full
  sweep): the existing scratch/hip-syntax/configure (rocm-7.1-syntax clang, gfx1201, ggml from
  /data/llm/toolchains/llama.cpp-3cf03257 - the same toolchains the harness names; the coder's sweep is
  stopped, its pid dead): the four changed compile units with a HIP part - **src/mm3/mm3_dspark.cu,
  src/mm3/mm3_model.cu, src/mm3/mm3_tp.cu, models/mm3/mm3_runtime.cpp - all OK (rc 0)**. The changed
  headers (mm3_draft_ring.hpp, mm3_dspark.hpp, mm3_model.hpp, mm3_spec.hpp) are not compile units and are
  exercised through those compiles (mm3_spec.hpp via mm3_runtime.cpp, mm3_draft_ring.hpp via both sides).
  No HIP part needed: models/mm3/tests/mm3_spec_test.cpp (not in the database - the check's configure has
  tests off - and a CPU-only test), the docs, the report.
- The booked memory, re-derived arithmetically from the stated geometry (the real pack is outside the
  worktree, so the pack-dependent terms were not recomputed; the coder's scratch/dspark_book.cpp is the
  provenance): the ring 5 layers x 2 runs x 4160 rows x 1024 B = **42,598,400 B = 40.62 MiB** a
  conversation, booked `fixed_bytes` x rows by the shared planner (app/model_host/host_plan.hpp:172,
  runtime/conv/src/store.cpp:271); the taps 5 x 1024 x 6144 x 4 = **125,829,120 B = 120.00 MiB**; the
  head card's +2,532,033,244 B = plan (2294.74 MiB) + taps splits exactly, and `draft_plan_bytes`'s
  external_ring delta is the ring by construction (src/mm3/mm3_draft_ring.hpp:82). The shared
  `draft_plan_bytes` is algebraically the old inline `plan_bytes`: `attn_part_floats(T,Hkv,splits) =
  T*Hkv*splits*16*130` (src/mm3/mm3_kernels.cuh:124) and `markov_part_floats() = 2*kMkBlocks = 1280`
  (src/mm3/mm3_kernels.cu:3170, kMkBlocks 640 at :1927) match the header's constants
  (src/mm3/mm3_draft_ring.hpp:20-21), and the ring term `2*ring*KV*2` per layer is the same figure.
- The one-copy move is real: `Draft::plan_bytes` now delegates (src/mm3/mm3_dspark.cu:757-759), the old
  engine call site keeps `external_ring` false (plan_memory returns above on host_kv,
  src/mm3/mm3_model.cu:2128-2130, so the argument is false wherever it runs), and the TP path passes
  false explicitly (src/mm3/mm3_tp.cu:686).
- Feature-OFF unchanged, piece by piece: `describe()` with no `--draft` adds no part, no caps, no work
  bytes (the `last && have_ring` guard, models/mm3/mm3_spec.hpp:263-266) and the only new refusal text is
  the dropped `--draft` one the plan mandates (models/mm3/mm3_spec.hpp:181-184 - prompt lookup stays
  refused); `layer_caches`'s new skip (models/mm3/mm3_spec.hpp:370) reaches no part that existed before
  (mm3 declared no fixed part); `decode()` without a drafter is the old batched path with the same checks
  (window width 1, tokens >= n - models/mm3/mm3_runtime.cpp:216-227, :246-256); the engine's non-host
  paths keep the old behaviour verbatim: the truncation branch under `!ext_ring` (src/mm3/mm3_dspark.cu:492-501),
  the ring allocation at load when `!external_ring` (:343-347), the context-feed failure returning false
  (src/mm3/mm3_model.cu:4949), the `--parallel` dspark refusal for `!host_kv` (:2255-2258), the
  over-placement info line for `!host_kv` (:2761); the engine's split-capacity dspark subtraction
  (src/mm3/mm3_model.cu:2384) cannot reach the host's placement (plan_memory returns early, and the
  runtime hands the engine the placement's `layer_split`, models/mm3/mm3_runtime.cpp:151, which the
  engine honours at src/mm3/mm3_model.cu:2399-2405).
- The drafter's contract, read against the shared code: `max_drafts` = block - 1 as DFlash's
  (models/glimmer/glm_model.cpp:401; src/mm3/mm3_model.cu `draft_block()`); the part checks mirror
  Glimmer's (models/mm3/mm3_runtime.cpp:70-77 vs models/glimmer/glm_model.cpp:423-428) with the plan's
  deliberate difference - a drafter error zeroes the counts and answers without drafts, never failing the
  step (models/mm3/mm3_runtime.cpp:57-62, :93-99; the engine's own feed failure turns it off the same way,
  src/mm3/mm3_model.cu:4936-4948); the logits layout the row-by-row path writes (models/mm3/mm3_runtime.cpp:238-241)
  is the window's `[rows][width][vocab]` the host's pick reads (runtime/sched/src/host_loop.cpp:2017,
  `cell_at` striding by width x vocab - runtime/sample/include/saguaro/sample/types.hpp:86); `settle()`
  synchronises the head's stream, the one the context feed is enqueued on (src/mm3/mm3_model.cu:2738 passes
  `hd.s`; :5746-5750), after the all-device sync that orders the taps (src/mm3/mm3_model.cu:4920-4933);
  the anchor/position semantics match the old program's round (`m.draft(next, pos, B, ...)` then
  `m.forward(win, ..., pos, ...)` - src/mm3/mm3_main.cpp:3066, :3081 vs models/mm3/mm3_runtime.cpp:82,
  :240).
- Locks / threads / stdout: no new locks anywhere in the diff; `off_` is atomic and `draft_failed_` is
  touched only by the one thread the host calls the model from (mm3 has `lanes()` 1 and `reads_beside()`
  false - models/mm3/mm3_runtime.cpp:570, :587); every new log line goes to stderr (the drafter's one-line
  failure, the engine's one-line feed failure, the load's info lines via mm3_runtime.cpp:162) - the family
  writes no stdout.
- Lints: product_name.py (D-069 - no decision by a card's product name in the diff; the report's card-test
  section naming mangonel's 4 x T4 is operational text, not code), stdout_lint.py, err_lint.py,
  no_include_source.py, layering.py, raw_alloc.py - **all pass**. check_env_ban.py fails on three
  PRE-EXISTING reads (engines/qfn/include/saguaro_qfn/core/mmq_load_notes.hpp:42,
  models/qfn/qfn_read.cpp:95, serve/server.py:11740 - all present at the base commit, none touched by this
  branch; the diff adds no new env read, verified by grepping it) - not this branch's finding.
- No generated file touched: serve/qfn_engine.py is absent from the diff (no serve/ change at all). No
  out-of-repo paths or secrets in the code: the test's pack goes to
  `std::filesystem::temp_directory_path()` and is removed at the end of main
  (models/mm3/tests/mm3_spec_test.cpp:612, :636 - RULES' /tmp-cleanup rule kept, CHECK never aborts so
  the removal always runs); the report's /opt/llm paths are card-test commands for the manager, not code.
- The report's reference quotes spot-checked present and as described: models/glimmer/glm_model.cpp:361
  (`GlimmerDrafter`), :399 (`kind` = dflash), :401 (`max_drafts` = block - 1), :403 (`propose`), :423-428
  (the part's size and card check), :3027 (`drafter()`); models/glimmer/glm_spec.hpp:276-279 (`drafter_kv`,
  `fixed_bytes` the ring), :228 (`caps.drafts`); models/nemochonk/model/nc_model.cpp:145, :151, :243;
  models/qfn/qfn_host.hpp:78, models/qfn/qfn_spec.hpp:306. `Mm3Drafter::propose` follows Glimmer's shape
  (the none/off/turn_off form, the part check, `out.n[i] = w`) with the one disclosed difference
  (`width_by_cost()` false - REPORT:34-36).
- The commit split is per step: 6e49caccee is the engine alone (the shared ring header, `external_ring`,
  `bind_ring`, the host gates in mm3_model.cu), 3807803fd9 the family (the declaration, the seat, the
  guard at src/mm3/mm3_dspark.cu:409-417, the tests), c12611d075 the design state and the report.

## Plan conformance

| # | Item (PLAN / the refs it names binding) | State |
|---|---|---|
| 1 | A REAL port: the part moves onto the shared code; the old program's loop is never called or wrapped for it (PLAN:3) | done - `Mm3Drafter` is a `spec::ModelDrafter` over the engine's `draft()`/`forward()` (models/mm3/mm3_runtime.cpp:41-104), the ring is the shared store's state part; nothing of saguaro-mm3's DSpark loop is called or wrapped (src/mm3/mm3_main.cpp untouched; 6e49caccee, 3807803fd9) |
| 2 | Reference for how a family does it: models/nemochonk, models/glimmer, models/qfn, quoted file:line in the report (PLAN:3; ref/RULES.md's QFN rule) | done - REPORT:28-36; every quote spot-checked present and as described above; the drafter's shape is Glimmer's line for line with the width difference disclosed |
| 3 | The old program (saguaro-mm3) keeps working unchanged and stays the default (PLAN:3) | done - src/mm3/mm3_main.cpp and the build system untouched; the engine's non-host paths verified byte-identical above (O3 is the one stricter reading, for a malformed pack only); REPORT:118's card test 5 pins it against the base build - a card run, listed below, the plan itself forbids one here |
| 4 | Unit 5 per the design: the ring as a state part, `propose()` over `draft()`, steps of width > 1 through the window path; widths, sampling and acceptance the HOST's, nothing of the old draft loop (PLAN:4) | done - the ring part declared and booked (models/mm3/mm3_spec.hpp:296-313, :263-266), `propose()` binds and runs `draft()` per request (models/mm3/mm3_runtime.cpp:54-90), width > 1 steps go row by row through `forward()` into the window (models/mm3/mm3_runtime.cpp:231-244); docs/design/MM3-ON-HOST.md's unit-5 section and state line updated (c12611d075) |
| 5 | A drafter error never ends an answer (PLAN:4) | done - one line to stderr, every count zeroed, the step made without drafts, off until the next load (models/mm3/mm3_runtime.cpp:57-62, :93-99); the engine's context-feed failure turns it off the same way (src/mm3/mm3_model.cu:4936-4948); the null-ring guard refuses a feed instead of writing through null (src/mm3/mm3_dspark.cu:409-417) |
| 6 | Must hold: same tokens with drafts on and off (greedy), one seed = one text, two chats, a chat parked in mid-answer (PLAN:4) | done as design and report; not runnable here - the plan itself says "NO card, no model start" (PLAN:2) - and the report is honest about it (REPORT:72-79 "Not proven") with the exact card-test commands (REPORT:92-120); card tests 2-4 below carry it |
| 7 | Tests: the family's fake-card tests plus one that FAILS without the change, proven by taking the change out and showing the failure (PLAN:5) | done - `test_dspark` (models/mm3/tests/mm3_spec_test.cpp:520-595) re-run here 187/0; the proof re-run here on a scratch copy with the ring declaration disabled: 165 checks, 2 failed at :540-541, exit 1 - exactly REPORT:59-62 |
| 8 | Commit per step; update the state in docs/design/MM3-ON-HOST.md; REPORT with done / not done (honest), the new card memory booked, the exact card test commands, known gaps (PLAN:5) | done - 6e49caccee + 3807803fd9 + c12611d075; the design's state, the unit table and the unit-5 section updated; the report's four sections present and honest; the booked figures re-derived (above) - with N1: the report file itself is committed, against ref/RULES.md's 12-28 line, and should come out of the tree at merge |
| 9 | CPU build and tests, CUDA + HIP compile of the changed files; NO card, no model start; ref/RULES.md binds (PLAN:2) | done - re-run here: mm3_spec_test (CPU), the four CUDA targets on nvcc 13.1 sm_80 -j 6 (rc 0), HIP -fsyntax-only on the four changed compile units (all OK, the sweep not restarted), the six lints; no card touched, nothing started; RULES' new-setting line kept (no new env read - check_env_ban's three failures are pre-existing, above) |

D-069 (the brief's binding rule): checked - no decision by a card's product name anywhere in the diff;
tools/lint/product_name.py passes; the figures (the ring, the taps, the work bytes) are read from the
pack's declared geometry and the engine's own arithmetic, never from a card's name.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree, verified);
ref/RULES.md - the plan's binding ref - checked line by line: its 12-28 "REPORT- files never committed"
line is violated by c12611d075 (N1, a manager action at merge), its build rule (only the touched targets,
at most 6 jobs, nice) and HIP rule (only the changed files, no full sweep) were followed here, its
switch rule is the `draft_switch` gate (off without `--draft`, one log line at load that it is on -
src/mm3/mm3_model.cu:2752-2756), its /tmp-cleanup rule the test's removal (above); D-069 above;
tools/review_lint.py passes on this file.

## GPU tests left to the manager

None of these were run here (the plan forbids a card run; the cards serve other work). They are the
report's own five, REPORT:97-120, on mangonel (4 x T4, hold file first), starting with one card and
`--max-context 8192` if the four-card load fails:

1. The load finishes and each card's used memory is at most the plan's figure (`--plan`, same flags with
   `--draft 6`): the head card carries about 2414.74 MiB more work than the drafts-off plan, and the ring
   part is booked per chat (40.62 MiB, 81.25 MiB at `--parallel 2`).
2. The on/off invariant: the drafts-on answer's first 32 tokens match Reference A (the same host, drafts
   off) within this engine's not-bit-repeatable spread (Reference A run twice for the spread).
3. The port fidelity: the drafts-on tokens match Reference B (the old program, `--dspark on`) within that
   spread.
4. `--parallel 2` with two chats answers both; a chat parked in mid-answer and brought back keeps its
   draft state (`settle()` orders the ring write) - this is also where the report's disclosed tap-copy
   ordering gap (REPORT:86-90) and O1's acceptance-rate note get their card check.
5. `saguaro-mm3` from this branch against its base commit: same start lines, same speed (the old program
   untouched - O3's stricter malformed-pack refusal is the only engine-path difference, unreachable for
   the real pack).

The report's "not proven" list (REPORT:72-79) matches what could and could not be verified here: every
CPU-side claim I could re-run was re-run and held; the answers, the speed, the memory figures and the
four invariants stay for the card.