# REPORT-ik2-joined-144 - Inkling 2: experts given away, experts from the drive, drafting and the server together

Branch `saguaro/q1-ik2-joined-144`, base the 1.4.4 line at 9e92f84f05 (the merge base with saguaro/q1-int-144), which
carries all four jobs: ik2-give (5fd13ddcf9..a12c403743), ik2-drive (3b94fd50d1, 66888bf802, 7ad3f6b85b), ik2-draft
(c00d894616, be0c63f79f, ab82f2f6d4, merged a9866338ca) and ik2-server (a5140668a1, 2aad2d0096, 805d73f3f0). CPU build
and tests, CUDA + HIP compile of the changed files; NO card, no model start (ref/RULES.md binds). The old program
(saguaro-ik2) is untouched and stays the default.

The four reports the plan names as sources: REPORT-ik2-give-144.md, REPORT-ik2-drive-144.md and REPORT-ik2-draft-144.md
are in git history and were read from there (scratch/R-give.md, R-drive.md, R-draft.md - the sibling worktrees are
outside this one and unreadable here). **REPORT-ik2-server-144.md does not exist anywhere in git history** - the
ik2-server branch has the three commits above and no report; its card steps are reconstructed from those commits and
docs/design/IK2-ON-HOST.md, and the design doc says so.

## The four jobs read together (the plan's five items, with file:line)

### 1. hosted_window and fast_block with SAGUARO_IK2_HOST_DRIVE on

**Answer: neither.** With drive ON the block path neither fetches through the drive's miss path nor reads RAM pages
that may have been given away - it would have read a **null table** (a device fault), because hosted_window ran
`fast_block` ungated:

- drive ON forces the cache path: its load sets `g_off_want = false` (src/ik2/ik2_main.cu:13000-13002), so
  `g_off_dynamic` is false (:13015).
- The block path's only expert-fetch branch is `if (g_off_dynamic)` over `off_cache_plan` (:8509-8524) - dead.
- `Ly.tab_blob`, the table `group_route_kernel` reads (`blob[g] = pp ? pp[i] : tab[e]`, src/ik2/ik2_kernels.cu:7113),
  is allocated only under `g_off_want && d == 0` (:14742) or on the resident path (:15314) - both false under drive -
  so it is null.
- The drive's miss path does not serve the block path either: under drive no page of the store is registered
  (:13790-13808; `g_offs.host` stays unset because :15050 requires `g_off_want`), and give / take / give_ram are gated
  off in that shape (:18126, :18319, :18694) - so no page the card reads was given away; the fault is the null table,
  and the drive's copy_in branch (:2057) serves the token path only.
- The engine's own callers gate the block path with `(g_fast || g_off_dynamic)` (:10359, :17837) and fall back to the
  token path (:17864, with the rollback at :17917). hosted_window had no such gate.

**Fixed** (commit 61082e65c8): `hosted_window` gates `block = g_fast || g_off_dynamic` - the engine's own gate - and
where the block path does not run the window runs through the token path instead: one forward pass over the row's
tokens, every cell's logits (`all_logits`), the convs recorded (`g_rec` restored for the call) for the next call's
rollback, and a drive read's error (`g_drive_err`) ending the call as `hosted_row`'s does.

### 2. hosted_window after a give or a take

**Answer: nothing to fix.** Everything block-side is either never captured in a hosted call or rebuilt after the
give/take:

- `hosted_drop_all` drops every slot's captured token/prompt graphs (ik2_main.cu:18104-18116), and the give and the
  take each call it (:18210, :18300).
- `g_bgraph` (:7822, captured at :8674) is never captured in a hosted call: `hosted_window` forces `g_graph = false`
  for the call (the block graph bakes one conversation's addresses; the rows are several conversations).
- `g_blk.recs` are re-pointed at each row's conversation by `host_recs` (:18495-18510) after the refresh.
- The offload tables are rebuilt by `off_tables` after `g_offs.tick = ~0ull` (:18211-18212, :18301-18302).

### 3. The DSpark drafter's memory and the verify window's buffers; may the give-way take the drafter's experts

**Answer: booked once, with drafting on and off; the give-way cannot take the drafter's memory.** No fix:

- `draft_rec` (the block path's conv records, VRAM) and `draft_meta` (the window's position, 16 B host memory) are
  declared unconditionally - "either way (DRAFT-3)": models/ik2/ik2_spec.hpp:30-33, :157-171 (`draft_rec_bytes`),
  :275-278, :310-325 (`describe()` declares both and the memory fit counts them; `kPartsPerMember` is 5). Drafting on
  or off, the state parts are the same.
- The DSpark drafter's weights are not in the plan at all: the engine allocates them (src/ik2/ik2_draft.cu:52-55) and
  applies its own fit - where the drafter does not fit, the load leaves it out and says so in a NOTE line
  (ik2_main.cu:14372-14380, :14406-14409).
- The give-way cannot take the drafter's experts: the DSpark drafter has no experts (no `_exps` tensors in
  ik2_draft.cu - it is an attention head over the passes that just ran), and its VRAM sits outside the EC pools
  `hosted_give` shrinks. The K/V-relief walk can give the drafter's room back (ik2_main.cu:811, :13998-14000,
  :11362-11363) - that is K/V, not experts, and a different path.
- Known nit (the draft review's own, 7d0f432621): the engine's per-visit record `dalloc` (:14009-14016, about
  14 MiB a card) is orphaned under hosted DSpark - the family's `draft_rec` part is what `hosted_bind` uses (:18374).
  Left alone deliberately: removing it would change the standalone shape's memory for no hosted gain.

### 4. serve/families/ik2.py refused drafting by name

**Fixed** (commit 6f8b182fbd) - the host does drafting, so it is translated, not refused. The host asks its drafters
only with the config's `"draft"` above 0 (runtime/sched/src/host_loop.cpp:174-176); the family's drafters are the
prompt lookup and the DSpark head (models/ik2/ik2_model.cpp:23-25, :297-303); the host's load already probes
`mtp-<pack>` beside the pack (app/model_host/host_main.cpp:839-843). Now:

- `--drafting on` / `--drafting auto` and `--draft` alone set `"draft"` to `DRAFT_WIDTH = 7` - the verify window's
  width (the window holds `kWindowMax = 8` tokens with the bonus: src/ik2/ik2_host.hpp:102; the family's `run_window`
  takes W <= kWindowMax, ik2_model.cpp:187-189; both drafters' `max_drafts()` are `kWindowMax - 1`). The engine's
  "auto" measures the drafter's width once on this PC; the host does not measure - on is on at the window's width, and
  the note says so.
- `--draft <path>` becomes `mtp_pack` (host_args' `--mtp`, host_main.cpp's `Config::draft`).
- `--drafting off` + `--draft` drops the path, as the old program's load clears it (ik2_main.cu:12323-12324).
- A pair keeps the width but names no pack (the family's bind does not name one there - ik2_model.cpp:36-39; the
  engine's `--draft` is one GPU only), said in a note.
- **The old program's default for this model stays the default**: its configs carry `--drafting off`, and off means no
  keys at all - the host's default `draft = 0` asks no drafter (host_main.cpp:101, :861; host_loop.cpp:174-176).
- `--spec` (QFN's drafting flag) is refused by name: no Inkling 2 program, old or host, knows it (the old program dies
  on it too).
- `--parallel` with drafting on is noted: the host drafts across its rows (host_loop.cpp:1847-1850), the old program
  turned drafting off there (ik2_main.cu:12326-12329).
- `SAGUARO_IK2_LOOKUP{,_MATCH,_WIDTH}` (the old engine's lookup knobs, read at ik2_main.cu:12325, :9369-9370) join
  `IGNORED_ENV`, so the start names them - the host's lookup is its own.

### 5. docs/design/IK2-ON-HOST.md

**Done** (commit 4c3bf201b6). The doc said drafting was "not on the host path yet" and the pool "does not give way
yet"; both landed since. Updated: the table's drafting row (the window over `fast_block(kLogits)` under the engine's
own gate, over the token path where it does not), the give-way sentence (give / take / drive), the refused list
(drafting out; the RAM refusal only with the drive off), the feature table's drafting row (translated since
ik2-joined-144), the units' states (2, 3, 9 done; 1, 4-8 not), unit 3's plan marked done, and ONE new section -
"The card tests, in order (one T4 first)": ten steps with commands and expected results, built from the three reports
and unit 9's commits. Its step 5 (drive ON) is the first exercise of this job's window fallback, and step 7's
two-chats case is where a width-1 step between two windows runs (a row near its end trims drafting for every row,
host_loop.cpp:1845-1847) - so both of this job's fixes are exercised there.

## The extra bug the reading found (fixed)

**The stale verify-window rollback.** The conv rollback ran only in `hosted_window` (via `block_rollback` under the
block branch). A width-1 step - `run()`, the one-token path - whose `pos` falls inside the conversation's last
verify window read the rejected tail's conv history: `fast_block` leaves the last window's inputs in the convs
(`conv_block_ch`, ik2_kernels.cu:6991-7015), and only the next window's `block_rollback` undid them. Reachable
whenever the drafter proposes nothing between two windows: a lookup mismatch, DSpark's context taken over by another
chat (the drafter's state is one conversation's, R-draft's known gap), or a row near its end - which trims drafting
for EVERY row of that step (host_loop.cpp:1845-1847). NemoChonk rolls back and clears its window at every begin
(models/nemochonk/model/nc_model.cpp:1164-1170, :1215-1216); `ik2_host.hpp`'s Row contract already promised the
rollback on every call.

**Fixed** in two commits:

- 61082e65c8 (engine): `window_open` (new, ik2_host.hpp - the test, named for the test) and `hosted_rollback` (new -
  rolls a conversation's `VisitState`s back through its `draft_rec` records, per conv, skipping null recs) run on
  every path: `hosted_row` and `hosted_par` roll each row back before stepping when its window is open;
  `hosted_window`'s block branch keeps `host_recs` + `block_rollback`, its new fallback branch runs
  `hosted_rollback`.
- 378ce1c36c (family): `run()` reads each row's `draft_meta` part (`window_meta`, new - null where an older layout has
  none; `run_window` stays the strict one) and hands the engine the row's `win_base` / `win_n`, then clears the window
  after the call (`clear_window_meta`, new: `win_base = -1, win_n = 0`). Without the clear the engine's rollback
  would restore the last window's cells - including the rejected draft's conv input - over the width-1 step's correct
  write.

## Done / not done (honest)

**Done:** the plan's items 1-5 (above); the stale-window bug with tests that fail without the fix; the design doc's
states and the one ordered card-test list; CUDA build of the touched targets clean; HIP -fsyntax-only of the changed
GPU files clean; the CPU tests green, one at a time; the fail-before proofs shown for all three test additions.

**Not done:** no card run - nothing here was measured on a card (the rules); the ten-step list is the plan for it.
`HOST_DEFAULT` stays False (the constant flips after the card tests, per the doc). `main`'s serve half stays. The
engine's orphaned record `dalloc` under hosted DSpark stays (item 3's nit). The DSpark drafter's acceptance is unknown
until card step 8.

## Tests run and their results

CPU only (no GPU binary ran, no engine, no model start; one module at a time):

- `ik2_host_test`: **352 checks, 0 failed** (scratch/build-cpu) - the six new `window_meta` / `clear_window_meta`
  checks. **Fail-before shown**: against the base ik2_model.hpp the test does not compile - "'window_meta' is not a
  member of 'fam'" (scratch/fb2).
- `ik2_hosted_call_test`: **18 checks, 0 failed** - the three new `window_open` checks. **Fail-before shown**: against
  the base ik2_host.hpp it does not compile - "'window_open' is not a member of 'ik2::host'" (scratch/failbefore).
- `ik2_store_test`: **29 checks, 0 failed**; `ik2_lookup_test`: **126 checks, 0 failed** (the family library changed).
- `serve/test_ik2_host.py`: **10 tests OK** - the new `test_drafting_goes_as_the_host_asks_it` (the translation, the
  pair, the refusals, the notes). **Fail-before shown**: against the base ik2.py it errors - "the model host does not
  draft yet (--drafting on)" (scratch/fb3).
- `tools/check_env_ban.py`: clean (3200 reads, all in the allowlist); `serve.test_legacy_env_warn` +
  `tools.test_settings_doc`: OK (23 tests).

**CUDA** (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, sm_75, CUDAToolkit_ROOT=/usr/local/cuda-13.1,
MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257, -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_IK2=ON; only the touched
targets, -j 6, nice): `ik2_engine`, `ik2_model`, `saguaro-ik2` - **all built, no error** (scratch/build_cuda1.log;
the pre-existing #177-D / #128-D warnings only). `ik2_engine` is the HOSTED library the family links, so the hosted
code compiled; `saguaro-ik2` is the standalone shape.

**HIP** (scratch/hip-syntax: tools/hip_syntax_check.py's configure once - rocm-7.1-syntax + llama.cpp-3cf03257,
gfx1201, 753 database entries; the tool's 668-file sweep was NOT run - scratch/hip_check.py runs -fsyntax-only over
only this branch's changed files' entries, with each entry's own flags): `src/ik2/ik2_main.cu` as-is **OK** and with
`-DSAGUARO_IK2_HOSTED=1` (ik2_engine's shape, which the database has no entry of its own - that is what covers the
hosted code) **OK** on all its entries; `models/ik2/ik2_model.cpp` **OK** (through it: ik2_model.hpp, ik2_host.hpp,
ik2_spec.hpp - and with `IK2_MODEL_ENGINE`, the shape the family links on HIP). **No HIP part**:
models/ik2/tests/ik2_host_test.cpp, models/ik2/tests/ik2_hosted_call_test.cpp (CPU tests, no database entries),
serve/families/ik2.py, serve/test_ik2_host.py, docs/design/IK2-ON-HOST.md.

## GPU tests left to the manager (I ran none - no card)

The ONE ordered list is in docs/design/IK2-ON-HOST.md, "The card tests, in order (one T4 first)" - ten steps with
commands and expected results (the family's greedy baseline; the engine's health; the host baseline; the give-way;
the drive; the RAM give-back under the drive; the prompt lookup, draft 0 vs 7 byte-identical with two chats and a chat
parked mid-answer; DSpark; the pair; the server unit - then `HOST_DEFAULT` flips last). Two steps are the first
exercise of this job's fixes: step 5 (drive ON forces the cache path, so every verify window runs through the new
token-path fallback) and step 7's two-chats case (a width-1 step between two windows - the rollback and the window
clear). The build line is in the doc's first lines (sm_75, -DSAGUARO_HOST_IK2=ON).

## Known gaps

1. Not measured on a card: everything under "GPU tests left to the manager".
2. The hosted window's token-path fallback (item 1's fix) is compile-verified only; its speed against the block
   path's is unmeasured (the drive report's T4 figures: dynamic 43, cache 33 tokens a second - the fallback is the
   token path, which is slower per token than either).
3. REPORT-ik2-server-144.md never existed; unit 9's record is its three commits and the design doc, and the doc's
   step 10 is reconstructed from them.
4. The engine's per-visit record `dalloc` (ik2_main.cu:14009-14016) is orphaned under hosted DSpark (about 14 MiB a
   card) - the draft review's nit, left alone (item 3).
5. The stale-window fix's contract is tested on the CPU (window_open, window_meta/clear_window_meta); the end-to-end
   interleave (a row near its end trimming drafting for every row, then the next window) needs the card - step 7.
6. `ik2_plan_test` was not re-run (ik2_plan.hpp is untouched by this branch; the give report's figures stand).
7. The report file matches this repo's local exclude (REPORT-*.md is normally not committed per ref/RULES.md 12-28);
   the plan names this one as a deliverable, so it is committed with -f - a manager action to git rm --cached it at
   merge, as with REPORT-mm3-dspark-144.md (review 38f1e8d3d2's nit N1).

## Open questions

- Whether the drive should serve the block path's fetch too (so a window under drive keeps the block path's speed) -
  the drive report's open question 1: it needs the fetch to re-stage a given expert through the host per visit, which
  the offload path's plan-then-copy pipeline does not have; the token-path fallback is the honest port for now.
- Whether `HOST_DEFAULT` flips after all ten steps pass, or only after the pair and the server unit (steps 9, 10).
- Whether the family's `--cells` should reach the host's booking (give/drive's open question; the give-way covers the
  gap).

## Commits

61082e65c8 item 1 (+ the conv rollback on every path); 378ce1c36c the family's half of the stale-window fix;
6f8b182fbd item 4 (the drafting translation); 4c3bf201b6 item 5 (the design doc's states and the ordered card-test
list); this report. Nothing pushed.