# FIX-REPORT-ling-draft-144 - the re-review's findings fixed (one critical, one nit)

Base: d8f806231a (the re-review's HEAD). Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST, re-review after the fix
round). Two commits, one per finding - 32ccee3db0 (finding 1, the critical) and 6cbb723161 (nit 2) - and this report.
CPU only: no GPU, no engine, no model start, no nvidia-smi; every path stayed inside the worktree (the tests ran with
TMPDIR=scratch/tmp). The one FIX-FIRST finding is fixed and pinned; the other nit is a manager decision the review
already accepted, so it is left as it stands with the reason.

## Finding -> what I changed (or why not)

### 1. CRITICAL - draft_row() and keep() leave the rope-level kMixed sentinel standing - CHANGED (32ccee3db0)

`bind_row()` sets **two** in-call sentinels: `meta.len = -1` (ling_host.cu:250) and, when the call turns the rows,
the conversation's rope level `kMixed` over `[0, row.pos)` (:251-252). `run()` puts **both** back (:275-276); the fix
round's `MetaGuard` put back only the first. So a drafted chat died exactly at the trained-context crossing - the
plan's "a chat that passes 262,144 positions" must-hold - in both paths the review names:

- a step whose row stands at `pos == 262144` (the host proposes before it decodes, host_loop.cpp:1883 -> :1942):
  `draft_row()` binds first, `end = pos + 1 = 262145 > ctx_train` with `level = kPlain`, so `host_turns_rows` is true
  (src/ling/ling_model.cu:2802-2804) and `kMixed` lands on `[0, 262144)`; `MetaGuard` restored `meta.len` but not the
  level, and the same step's `decode()` -> `bind_row(fresh)` read `kMixed` and refused the chat at its own guard
  (ling_host.cu:227-230) - with it the step's other rows, since `decode()` returns on the first failed row (:124).
- a width>1 step crossing from below: `draft_row()` binds below the boundary (no leak) and `decode()`'s `run()` turns
  and restores correctly, but `keep()` then binds with `fresh = false`, `level = kYarn` and `w.pos <= ctx_train`, so
  `turns` fires again, `kMixed` is marked and never put back - and the **next** step's `decode()` dies the same way.

The fix is the review's own first option - the put-back `run()` has, mirrored - because the second (binding so
`turns` cannot fire) is not available: `host_turns_rows` is the engine's own rule and the engine really does turn the
rows on these calls (`host_bind` re-rotates them, src/ling/ling_model.cu:2784-2792), so the mark is honest and the
put-back is owed.

- **models/ling/ling_spec.hpp**: `RopeGuard`, next to `set_row_level`/`row_level` - the rope half of bind_row's
  put-back. It holds the part index, the conversation's view, whether `bind_row()` turned the rows, the call's start
  position, and a callable that reads the engine's rope level **once the call is done**; its destructor writes that
  level back over exactly `[0, pos)` - the span `bind_row()` marked, no wider - on every exit of the scope it lives
  in, a failure included. It does nothing when the call did not turn the rows (nothing was marked) or when the
  conversation has no rope part (the context is within the trained one).
- **models/ling/ling_host.cu**: `draft_row()` holds `const RopeGuard rope{...}` beside `MetaGuard`, from the
  successful `bind_row()` to its return - so both sentinels now go back on every exit, and a draft's error can no
  longer end the answer. `keep()` holds one per row, right after its `bind_row(fresh = false)`, so the mark goes back
  before the next row binds and before the following step's `decode()` reads it. `run()` is unchanged: it already
  restores both by hand, and a call that fails half way still leaves them standing on purpose (only a call at 0 is
  taken after it) - the guards are for the two calls that owe the put-back on every exit.
- **The level written back is the engine's, not the one the call started at**, which is the part that is easy to get
  wrong and is why the guard takes a callable: at the crossing `mtp_step` -> `kv_conv_advance` -> `rope_raise()`
  (src/ling/ling_model.cu:6543, 721-722) re-rotates the stored rows and raises `rope_level_` to 1 mid-draft, and in
  `keep()`'s reverse case `host_bind` un-rotates them and drops it to 0 (:2784-2794). Reading the level at exit puts
  back what the rows are actually at.
- **Pinned** (the review's ask: a test that drives bind_row's turn/restore contract the way `meta_guard` pins the
  `meta.len` half): `rope_guard()` in models/ling/tests/ling_draft_test.cpp, over a real `KvView`/`PartIndex` with a
  rope part - the mark stands inside the call, the exit puts the engine's level back over `[0, pos)` **and no wider**
  (the byte at `pos` is checked to still be the mark), a failed draft puts it back too, a call that did not turn the
  rows puts nothing back, and a conversation with no rope part is untouched.
- **Shown to fail without the fix** (the review's ask, as for the last round): `RopeGuard`'s put-back taken out (the
  mutation, nothing else) -> ling_draft_test **3 failed** (FAIL 176/177/186); restored -> **42 checks, 0 failed**.
  As last round, the engine-side path itself needs a card - no CPU test reaches the real engine's rope turning - so
  the pin covers the turn/restore contract, which is the part that was wrong.

### 2. NIT - ling_draft.hpp:62, a -Wsign-compare on branch-new code - CHANGED (6cbb723161)

`out.q[...] = k < q.size() ? ... : 1.0f` compared `int k` with `size_t q.size()`. `k` is cast to `size_t` now; the
code is unchanged (`k` is non-negative and bounded by `n`, and `n <= q.size()` on the branch that fills `q` - the
`1.0f` arm is for a drafter that returns fewer probabilities than drafts). The HIP pass on ling_host.cu is clean of
it (below); the CUDA build never carried the flag on that file, which is why only the HIP pass showed it.

### 3. NIT - books_ is never pruned - NOT CHANGED (the manager's decision; the review accepted the reason)

Unchanged from the last round, and the review says so explicitly ("the coder's FIX-REPORT reasoning is sound and I do
not contest it ... Noted so the manager owns the decision; it is not a merge blocker on its own"). In short: the
`Model` interface has no conversation-end hook (`settle` fires per request, not per conversation end), adding one is
a cross-cutting change (Model + HostLoop + every family), and evicting a LIVE conversation's `MtpBook` is not
provably safe on CPU - a fresh book drops `mtp_draft`'s catch-up start and the block's `mla_decode` reads the whole
K/V history, so garbage would persist. The growth is modest and leak-free in kind (one `int` a position per chat that
ever drafted, ids never reused). Left to the manager; the full reasoning is in the previous round's report, which is
in git history (face8dabea).

## What I ran (all in this worktree, CPU only, no GPU touched)

- **CUDA build of the targets the fixes touch** - `scratch/build-cuda` as configured
  (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, sm_75): `ling_model` (carries ling_host.cu and
  register.cpp), `ling_spec_test`, `ling_draft_test`, `ling_unit_test`, `nice -n 10 ninja -j 6`: **rc 0, zero
  warnings, zero errors**.
- **The plan's test modules, one at a time** (TMPDIR=scratch/tmp, inside the worktree): `ling_spec_test` **180
  checks, 0 failed**; `ling_draft_test` **42 checks, 0 failed** (34 before; +8 from `rope_guard`); `ling_unit_test`
  **ALL PASSED**. None of the three references a CUDA/GPU symbol - they are CPU-only.
- **The finding-1 pin shown to fail without the fix**: RopeGuard's put-back taken out -> ling_draft_test 3 failed;
  restored -> 42/0 (above).
- **HIP `-fsyntax-only` on the branch-changed files with a HIP part** - through the commands in
  `scratch/hip-syntax/configure/compile_commands.json` (the once-run `tools/hip_syntax_check.py --rocm ... --ggml ...
  --arch gfx1201` configure, 737 entries; its full sweep stays stopped, per the brief) with `-Wall -Wextra`:
  `models/ling/ling_host.cu`, `src/ling/ling_model.cu`, `models/ling/register.cpp` - **all rc 0**. The warning census
  (scratch/fix2-hip/): `ling_host.cu` **0 sign-compare** (the review's two are gone; what is left is pre-existing -
  one `nodiscard` at ling_host.cu:335 in `copy_logits`, untouched, and two unused-function warnings from the ROCm
  toolchain's own header), `ling_model.cu` 0 sign-compare, `register.cpp` 0 warnings.
- **No HIP part, so no check needed**: `models/ling/ling_spec.hpp`, `models/ling/ling_draft.hpp`,
  `models/ling/ling_window.hpp`, `models/ling/ling_host_seam.hpp` (untouched this round) and
  `models/ling/tests/ling_draft_test.cpp` - none is in the configure's database; the headers compile inside the two
  `.cu` above, and the test is a plain C++ target built by the CUDA build above.
- **serve/qfn_engine.py**: not touched by this diff (as at review; no generator/source change owed).

## Card runs left to the manager (none run here, per the brief)

The branch report's eight (REPORT-ling-draft-144.md "The card runs left to the manager", T4 first) stand, with the
previous round's three updates (run 1's describe carries `mtp_lat`/`mtp_kpe`/`mtp_h`; runs 3-7 can be run as written;
run 8's load line under `--draft 0`) and this round's one:

1. **Run 7 ("a chat past 262,144 positions") can now be run with `--draft` on.** The review held that it "will fail
   while finding 1 stands if it is run with `--draft` on"; finding 1 is fixed and pinned, so the drafted chat should
   cross the boundary. It is the run that proves the fix on a card - the CPU tests cannot reach the engine's rope
   turning.
2. **Runs 3-6 (the drafted answers) are unaffected by this round** - finding 1 is feature-ON only and only bites at
   the `ctx_train` crossing, which those runs do not reach; they were already unblocked by the last round.
3. **A default host run (`--draft 0`) is unchanged by this round**: with the feature off, `drafter_` is never built,
   so neither `draft_row()` nor `keep()`'s bind runs at all, and `run()`'s restore is the only one in the path.

## Rules

- **D-069**: no decision by a card's product name anywhere in the diff (the room rule reads `vram_bytes` only;
  `drafter_on`, models/ling/ling_spec.hpp:497-533, untouched this round).
- **ref/RULES.md**: the load line still says what the drafter will offer (last round's nit 4, unchanged). Feature OFF
  stays byte-identical: none of these commits touches the off path - `RopeGuard` is held only in `draft_row()` (never
  built when the drafter is off) and in `keep()`'s per-row bind (which returns at `rows.empty()` before any bind at
  width 1), and `run()`'s off-path restore is untouched.
- No push: the commits carry locally; pushing is the manager's job.