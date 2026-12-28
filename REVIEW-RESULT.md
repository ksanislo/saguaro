# REVIEW-RESULT-ling-draft-144 - Ling's MTP drafter on the model host (re-review after the fix round)

VERDICT: FIX-FIRST

Re-review of `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (now face8dabea, 13 commits: the six
originals + the report + the seven fix commits) against PLAN-ling-draft-144.md, REPORT-ling-draft-144.md and
FIX-REPORT.md. The two criticals and nits 3/4/5/7 from the first review (efdc8a6897) are genuinely fixed and pinned;
the CUDA build of the changed targets is rc 0 with zero warnings, the HIP `-fsyntax-only` pass is clean on the three
changed files with a HIP part, and the three CPU test modules pass (ling_spec_test 180/0, ling_draft_test 34/0,
ling_unit_test ALL PASSED - re-run here). But the fix round is INCOMPLETE in a way that matters: `bind_row()` sets
two in-call sentinels, and the MetaGuard that cured the first only puts back one of them. `draft_row()` and `keep()`
still leave the rope-level `kMixed` sentinel standing whenever a call turns the rows, so an elastic-YaRN chat dies
exactly at the trained-context crossing - the plan's own "a chat that passes 262,144 positions" must-hold. That is
FIX-FIRST. It is a coder-fixable defect (one restore, mirrored from `run()`), so this is not a BLOCKED situation.

Rules checked: D-069 (no decision by a card's product name anywhere in the diff - the room rule reads `vram_bytes`
only, `drafter_on()` models/ling/ling_spec.hpp:497-533; the report's "one T4 first" is the manager's card-run order,
not code). plans/arch-next/SPEC-saguaro.md is not present in this worktree, so D-069 - named in the brief - is the
only rule id checkable; the diff carries no `@rule` tags.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | the MTP block's K/V and its ring of hidden rows as two declared state parts (follow a chat through park, checkpoint, save, load) | done (commit 0d23552120, reworked by b550f0d129: the block's K/V is now TWO per-cell parts the engine can stride - `mtp_lat` (`bytes_per_cell = lat_row_bytes`, ling_spec.hpp:294-300) and `mtp_kpe` (`bytes_per_cell = n_rot * 2`, :301-307) - plus the fixed `mtp_h` ring (:308-314); `drafter_states()` binds each from its own region (:375-393); `store_round` writes each the way the engine strides it. This is the correct fix for the first review's critical 2 - the engine addresses `lat + p * lat_row_bytes` and `k_pe + p * n_rot` as two contiguous arrays (src/ling/ling_kernels.cu:510,520,533), which one interleaved cell could not match) |
| 2 | `Step.width > 1` through `step_window`/`commit_window`, the recurrent KDA state right after a partly accepted window, saguaro-ling's rule quoted | done (commit 62b38cae64: `decode()` runs `step_window()` per row, `keep()` binds and `commit_window()`s, ling_host.cu:107-159; `ling_window.hpp` is the no-device bookkeeping. The quote is sound: the old program calls the engine's `step_window`/`commit_window` whose partly-accepted rule is the `kda_conv_rollback` -> `kda_commit_window` pair at src/ling/ling_model.cu:6411-6413) |
| 3 | a `ModelDrafter`; widths, sampling and acceptance are the HOST's; a drafter error never ends an answer | done (commits 4b028fa360, 401057a360: `LingDrafter`, ling_draft.hpp:29-72, over the engine's `mtp_draft()`; `sizes_alone()`/`width_by_cost()` false; a refused row gets `n = 0` and the step goes on, ling_draft.hpp:52-57; only an unbound drafter fails the call) |
| 4 | on by default where the model has the MTP block and the plan has room; off by the host's usual switch | done (commits 9ac36da922, 1986be6b4d, fa2854cc0c: `drafter_on()`, ling_spec.hpp:497-533, Glimmer's rule plus the head-card room rule; the host's `--draft` is the switch, host_main.cpp:861 sets `cfg.drafter = true` either way. The report's gap 6 / open question 1 are honest: the block loads by default but drafting is OFF by default (`a.draft = 0`, host_main.cpp:101), and whether `--draft 0` should skip loading the block is a host-wide decision left to the manager) |
| - | "Must hold" invariants (greedy parity, one seed one text, two chats, parked mid-answer, past 262,144) | the plan's header binds "NO card, no model start" today, so these are measured on a card, not testable here; the report lists the eight card runs for the manager. BUT the "past 262,144 positions" invariant is broken by finding 1 below whenever drafting is on - card run 7 (`--max-context 524288`) cannot pass with `--draft` on until it is fixed |
| - | Tests: the family's fake-card tests plus one that FAILS without the change, proven | done (ling_spec_test 180/0 and ling_draft_test 34/0 re-run here, both green; the report and FIX-REPORT show the take-out proofs: `drafter_on()` forced false fails the declaration checks, `propose()` failing the whole call on a refused row fails 2, and the MetaGuard put-back removed fails `meta_guard` 2). The tests do NOT reach finding 1 - no CPU test runs the engine's rope turning (see finding 1) |
| - | Commit per step; REPORT with done/not done, card memory booked, exact card test commands (one T4 first), known gaps | done (the step commits + the report + the fix commits; the REPORT and FIX-REPORT carry all four pieces, honestly) |

No plan step is missing or deferred by the coder; the four numbered items are implemented and committed. The verdict
is FIX-FIRST on the correctness finding below, not on plan conformance. The one conformance row that is not green is
the "past 262,144" must-hold, which finding 1 breaks on a card.

## Findings

### Critical - FIX-FIRST

1. **`draft_row()` and `keep()` leave the rope-level `kMixed` sentinel standing, so an elastic-YaRN chat dies at the
   trained-context crossing - the plan's "past 262,144 positions" invariant.** `bind_row()` sets TWO in-call
   sentinels: `meta.len = -1` (ling_host.cu:250) and, when the call turns the rows, the conversation's rope level is
   marked `kMixed` over `[0, row.pos)` (ling_host.cu:251-252, `turns = engine_->host_turns_rows(row.pos, end, level)`,
   `if (turns) set_row_level(index_, row.kv, 0, row.pos, kMixed)`). `run()` puts BOTH back: it restores `meta.len`
   (:276) and re-writes the rope level to the engine's post-call level over the span it turned (:275,
   `set_row_level(index_, row.kv, b.turns ? 0 : row.pos, row.pos + done, engine_->rope_level() ? kYarn : kPlain)`).
   The fix round's `MetaGuard` (ling_spec.hpp:60-66, held in `draft_row()` at ling_host.cu:310) puts back only the
   FIRST - `meta.len`. The coder's own comment at ling_host.cu:308-309 names the contract MetaGuard only half-keeps:
   "the sentinel bind_row() set goes back on every exit - a failure included - or the same step's decode is refused".
   `bind_row` sets two; MetaGuard restores one.

   Neither `draft_row()` (ling_host.cu:288-322) nor `keep()` (ling_host.cu:133-159) has any `set_row_level` restore
   (the only two call sites in the file are bind_row's :252 and run's :275). `host_turns_rows` (src/ling/
   ling_model.cu:2802-2804) is `yarn_elastic_ && pos > 0 && (end > ctx_train) != (level == 1)`, and `yarn_elastic_`
   is armed exactly when `o_.ctx > c_.ctx_train` (ling_model.cu:1335) with `ctx_train = 262144` (ling_gguf.hpp:26) -
   i.e. precisely the >262,144 regime the rope part exists for (declared only `if (ctx > c.ctx_train)`,
   ling_spec.hpp:316). Concretely, a chat with `--max-context 524288` and drafting on, decoding up to the boundary:
   - the step whose row stands at `pos == 262144` (the last `kPlain` position, `rope_level_` still 0 because no call
     has written past `ctx_train` yet - ling_model.cu:721 raises it only when `tok_end > ctx_train`): the host runs
     propose BEFORE decode (host_loop.cpp:1883 -> :1942), so `draft_row()` binds first. `end = pos + 1 = 262145 >
     ctx_train`, `level = kPlain`, so `turns = true`, `kMixed` lands on `[0, 262144)`, and `draft_row` returns with
     the guard having restored `meta.len` but NOT the rope level. The same step's `decode()` -> `bind_row(fresh)` then
     reads `level = row_level(...) = kMixed` and fails its own guard at ling_host.cu:227-230 ("failed while its rows
     moved to another rope level: only a call at 0 is taken") - the chat dies on its first step at the boundary, and
     with it the step's other rows (`decode()` returns on the first failed row, ling_host.cu:124).
   - a width>1 step that crosses from below (`w.pos < 262144 < w.pos + W`): `draft_row` binds below the boundary
     (`turns = false`, no leak) and `decode()`'s `run()` turns and restores correctly, but `keep()` (host_loop.cpp:
     2034/:2053) then binds with `fresh = false`, `level = kYarn`, `(w.pos > ctx_train) = false`, so `turns = true`
     again, `keep()` marks `kMixed` and returns without restoring - the NEXT step's `decode()` dies the same way.
   So between the two, any drafted chat that reaches 262,144 positions loses itself there. The CPU tests cannot see
   it (no engine, no rope turning; `ling_draft_test` uses a fake `DraftRow`), and the report's gap 1 admits no card
   has run any of it - but card run 7 is exactly this chat, and runs 3-7 with `--draft` on cannot pass while it
   stands. It is also the feature's own use case: the drafter is only ever exercised with `--draft N > 0`, and the
   plan's "same tokens with drafts on and off" plus "past 262,144" must both hold with the feature on. Fix: give
   `draft_row()` and `keep()` the rope-level restore `run()` has (each binds through `bind_row`, so each owes the
   `set_row_level` put-back on every exit - or, if a draft/commit is not to turn the trunk's rows at all, bind them
   so `turns` cannot fire); pin it with a test that drives `bind_row`'s turn/restore contract the way `meta_guard`
   pins the `meta.len` half. NOTE for the manager: this is a real defect in the branch's own new code (steps 2-3),
   not a regression from the fix round, and it is coder-fixable - hence FIX-FIRST, not BLOCKED.

### Nits

2. **`models/ling/ling_draft.hpp:62` - a `-Wsign-compare` warning on branch-new code, visible in the HIP pass.**
   `out.q[...] = k < q.size() ? ... : 1.0f` compares `int k` with `size_t q.size()`. The HIP `-fsyntax-only` pass on
   `ling_host.cu` (clang `-Wall -Wextra`, scratch/review2-hip/warnings.log) reports it twice; `register.cpp` is now
   0 warnings and `ling_model.cu` 0 sign-compare (147 pre-existing). It is NOT in the CUDA build because `ling_host.cu`'s
   nvcc command carries no `-Wsign-compare` (only the CXX `register.cpp` gets `-Wall -Wextra`) - the same class as the
   first review's nit 3, on a line that review's `hip_check.py` (return-code only) did not surface. Correct code
   (`k` is non-negative); cast `k` to `size_t` or compare against `(size_t)`-cast `q.size()` for a clean HIP pass.

3. **`books_` is never pruned (first review's nit 6) - left to the manager, reason accepted.** The coder's FIX-REPORT
   reasoning is sound and I do not contest it: the `Model` interface has no conversation-end hook (`settle` fires per
   request, not per conversation end), adding one is a cross-cutting change (Model + HostLoop + every family), and
   evicting a LIVE conversation's `MtpBook` is not provably safe on CPU (a fresh book drops `mtp_draft`'s catch-up
   start and the block's `mla_decode` reads the whole K/V history, so garbage would persist). The growth is modest
   and leak-free in kind (one `int` a position per chat that ever drafted, ids never reused). Noted so the manager
   owns the decision; it is not a merge blocker on its own.

## The first review's findings - verified fixed here

- **Critical 1 (`draft_row()` left `meta.len` at -1)**: FIXED by `MetaGuard` (ling_spec.hpp:60-66; held at
  ling_host.cu:310) and pinned by `ling_draft_test`'s `meta_guard` (FIX-REPORT shows the put-back removed -> 2 failed,
  restored -> 34/0). The `meta.len` half of bind_row's contract is now kept on every exit. (The other half - the rope
  `kMixed` - is finding 1 above.)
- **Critical 2 (the `mtp_kv` interleaved cell overlapped itself)**: FIXED by splitting the block's K/V into the two
  strided parts `mtp_lat` + `mtp_kpe` (ling_spec.hpp:294-307), bound from their own regions (`drafter_states()`,
  :375-393) and written in `store_round` the way the engine strides them; `draft_row()`'s room check reads both
  (ling_host.cu:296-303). The declared strides now match src/ling/ling_kernels.cu:510,520,533 exactly.
- **Nit 3 (two `-Wsign-compare` in `placement_of`)**: FIXED - `n` is `size_t` (ling_spec.hpp:540); the CUDA rebuild
  of the changed targets is rc 0 with zero warnings and the HIP pass on `register.cpp` is 0 warnings (verified here).
- **Nit 4 (the load line lied under `--draft 0`)**: FIXED - `max_drafts()` reads the host's switch first
  (ling_host.cu:195-198) and the load line says "the MTP block is loaded, but the host offers no drafts (--draft 0)"
  when it is 0 (ling_host.cu:72-79).
- **Nit 5 (`keep()`'s early return leaked the previous row's book)**: FIXED - the `r >= views_.size()` refusal now
  `unbind(b)`s before returning (ling_host.cu:142-145).
- **Nit 7 (missing trailing newlines)**: FIXED - ling_draft.hpp, ling_window.hpp, ling_host.cu, ling_draft_test.cpp
  each end with a newline (verified).
- **Nit 6 (`books_` never pruned)**: not changed, with the reason above (nit 3 here) - a manager decision, accepted.

## Checked and clean

- **Feature OFF is byte-identical**: with `shape_.drafter` false the path is `decode()` at W = 1 -> `step_window`
  verbatim, `keep()` returns at `rows.empty()` before any bind (ling_host.cu:134-135; WindowLog::keep is empty at
  width 1), `drafter_` is never built so propose/draft_row never run, and no drafter part is declared. None of the fix
  commits touch the off path (MetaGuard and the mtp split are drafter-only; `max_drafts()`/the load line are gated on
  `shape_.drafter && engine_->has_mtp()`). Finding 1 is feature-ON only. The first review's checked-and-clean analysis
  stands.
- **Generated file**: `serve/qfn_engine.py` is not touched by this diff (no generator/source change owed).
- **Locks/threads/stdout**: no new locks, none nested (`MetaGuard` is a plain struct); the family stays one lane
  (`log_(1)`, ling_host.cu:28) and `views_`/`books_` are touched only inside a lane's call; the new `fprintf(stderr)`
  lines are single lines.
- **No paths outside the repo, no secrets** in the code; the reports' toolchain paths are the sanctioned
  `/data/llm/toolchains` ones the brief itself names.
- **D-069**: no product-name decision in the code (the room rule reads `vram_bytes`, `drafter_on()`; the planner
  refuses a plan whose bytes do not fit).
- **Test change is legitimate, not a weakening**: `tests/ling_unit_test.cpp:1544-1551` flips the seam check from
  "the drafter is refused" to "the drafter is on the host's state", matching `seam::refusal()` dropping the mtp
  refusal (ling_host_seam.hpp:16-23) because the block's K/V and ring are now host state parts; the parallel/tp
  refusals still stand. Both files are unchanged since the first review accepted this as a strengthening.

## What I ran (all in this worktree, CPU only, no GPU touched)

- **CUDA build of the changed targets** - `scratch/build-cuda` as configured (`-DCMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc`, sm_75), forced a recompile of every changed translation unit and built
  `ling_engine`, `ling_model` (carries `ling_host.cu` + `register.cpp`), `ling_spec_test`, `ling_draft_test`,
  `ling_unit_test` with `nice -n 10 ninja -j 6`, then a clean recompile of `ling_model.cu`: **rc 0, zero warnings,
  zero errors** (the first review's two `-Wsign-compare` are gone). Log scratch/review2-cuda-build.log,
  scratch/review2-cuda-engine.log.
- **HIP check of the changed files** - `-fsyntax-only` through the commands in
  `scratch/hip-syntax/configure/compile_commands.json` (the once-run `tools/hip_syntax_check.py --rocm ... --ggml ...
  --arch gfx1201` configure, 737 entries; its full sweep stays stopped, per the brief) on the branch-changed files
  with a HIP part: `models/ling/ling_host.cu`, `src/ling/ling_model.cu` - **all rc 0, no error**. `models/ling/
  register.cpp` (not branch-changed, but it includes the changed `ling_spec.hpp` and is where nit 3 surfaced) is also
  **rc 0, 0 warnings**. The warning census (scratch/review2-hip/): `ling_host.cu` 13 warnings of which 2 are the
  `ling_draft.hpp:62` sign-compare (nit 2 here), `ling_model.cu` 147 pre-existing (0 sign-compare), `register.cpp` 0.
  **No HIP part, so no check needed**: `ling_spec.hpp`, `ling_window.hpp`, `ling_draft.hpp`, `ling_host_seam.hpp`,
  `ling_model.hpp` (headers, compiled inside the two `.cu` above) and the three test files + `models/ling/
  CMakeLists.txt` (none is in the configure's database).
- **The plan's test modules, one at a time** (TMPDIR=scratch/tmp, inside the worktree): `ling_spec_test` **180
  checks, 0 failed**; `ling_draft_test` **34 checks, 0 failed**; `ling_unit_test` **ALL PASSED**. Matches FIX-REPORT.
  None of the three references a CUDA/GPU symbol - they are CPU-only.

## Card runs left to the manager

The report's eight (REPORT-ling-draft-144.md "The card runs left to the manager", T4 first) stand, with the FIX-REPORT's
three updates (run 1's describe now carries `mtp_lat`/`mtp_kpe`/`mtp_h`; runs 3-7 could not pass before the first
review's two criticals and can be run as written now; run 8's load line under `--draft 0`). ONE addition from this
review: **run 7 ("a chat past 262,144 positions") will fail while finding 1 stands if it is run with `--draft` on** -
the drafted chat dies at the boundary. It should be run after finding 1 is fixed, or with `--draft 0` to confirm the
non-drafted path (which is unaffected). Nothing GPU-bound was run here, per the brief.