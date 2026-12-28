VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT-glm-draft-144 (round 2)

Reviewed `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (nine commits: `de8c10a52f` the engine half,
`563f2484e7` its report, `344296d86d` the round-1 review's engine fixes, `fec9158eb3` the family half,
`3c3a234cbf` the test that fails without the change, `0cd9c39103` the design-doc state, `4616372d18` +
`92daa5f572` the report, `c483168159` FIX-REPORT) against PLAN-glm-draft-144.md, REPORT-glm-draft-144.md,
FIX-REPORT.md, the round-1 REVIEW-RESULT (the working tree's previous REVIEW-RESULT.md), ref/RULES.md (1.4.1) and
docs/design/GLM-ON-HOST.md unit 4. This is the re-review after round 1's FIX-FIRST: every round-1 ground is now
done (the plan-conformance table below), every MEDIUM / LOW finding is fixed in code (verified below with
file:line), and the two nits left are documentation-level only.

What I ran here (no GPU, no model start - the cards serve other work):

- **CUDA build of the changed targets**: forced a recompile of the four changed `.cu` objects into `maya_engine`
  and of `models/glm/glm_model.cpp` into `glm_model` (touched the changed sources; nvcc 13.1,
  `CMAKE_CUDA_ARCHITECTURES=90`, Release, `-j 6`, `nice -n 10`) - clean; the only warnings are the two
  pre-existing `glm_fast_path.cu` ones the report names (#549-D at :6284, #177-D at :11370), in code this change
  does not touch. `glm_host_pack_test` and `glm_draft_test` relink clean; `glm_spec_test` / `glm_mem_route_test`
  need no relink (they link no changed object - `ninja -n` says no work; both test unchanged headers).
- **HIP check of the changed files**: the configure from the earlier runs is current
  (`scratch/hip-syntax/configure`, ROCm 7.1-syntax clang++, gfx1201, its `compile_commands.json` has one entry
  per file). `-fsyntax-only` through each changed file's own entry (the entry's flags, nothing added), via
  `scratch/hip_check_changed.py`: the five changed files the HIP build compiles - `src/core/glm_host.cu`,
  `glm_model.cu`, `glm_mtp_rows.cu`, `glm_fast_path.cu`, `models/glm/glm_model.cpp` - are **all five clean**.
  The shared headers (`include/saguaro/core/glm_model.hpp`, `models/glm/glm_model.hpp`, `glm_pack.hpp`) have no
  compile entry of their own and are covered by those TUs; `glm_draft_test.cpp` is not in the HIP build. No
  changed file the HIP build compiles lacks a check. (The configure's 668-file sweep is the integration's to run
  once; this run checked the changed files only, as the instruction says.)
- **CPU-only test modules the plan names, one at a time** (TMPDIR kept inside the worktree): `glm_spec_test: ok`,
  `glm_host_pack_test: 78 checks, 0 failed`, `glm_mem_route_test: ok`, `glm_draft_test: 38 checks, 0 failed` -
  matching the report's claims.
- **The fail-without-the-change proof, done independently**: the family files (`glm_pack.hpp`, `glm_model.cpp`,
  `glm_model.hpp`) reverted to `563f2484e7`, `glm_draft_test` rebuilt -> **18 of 38 checks fail, exit 1**;
  restored to HEAD, rebuilt -> **38/0**. The test really exercises the change.

Rules checked: ref/RULES.md 1.4.1 - no card run and no model start here (the card invariants are listed for the
manager, REPORT "Card runs"); build only the touched targets at most 6 jobs nice -n 10 (done above); HIP only the
changed files through compile_commands.json, never the full sweep (done above); the QFN / family references read
and quoted file:line (nemochonk nc_model.cpp:145-157/:243/:2849, glimmer glm_model.cpp:361-466/:3027, qfn
mtp.hpp:43/:58/:612 - I re-read all of them, the quotes hold); every change behind its own switch, OFF until
measured, one log line at load saying it is on (the switch is `ModelConfig::draft` / `--draft`, default -1 = off;
the load line reads "N drafts a row" when on, the byte-identical "drafts off" when off); every new buffer booked
in the plan (REPORT "Memory booked", and `glm_pack.hpp`'s `fixed_bytes` / `draft_work_bytes` re-derive the
engine's arithmetic, which `glm_draft_test` checks); commit per piece, no push (nine commits on the local
branch; pushing is the manager's). plans/arch-next/SPEC-saguaro.md is not present in this worktree, so there are
no SPEC rule ids to name. D-069: no decision by a card's product name anywhere in the diff - the T4 / RX 9070 /
RTX 5090 mentions are pre-existing comments and a pre-existing doc line, none new.

## Round-1 findings - all fixed (verified in code)

- **M-1 (no `kda_head_dim == 128` guard)** - fixed: `host_win_ok` refuses a part with recurrent layers whose
  `kda_head_dim != 128` (`src/core/glm_host.cu:742-748`), as the program's `mtpw_commit` and the kernels do.
- **M-2 (`keep == 0` record passed the anchor check and read out of span)** - fixed twice over: a record stands
  only after the window's stream-sync succeeds (`glm_host.cu:930-934`), and `host_draft_run` takes `keep < 1` as
  no record (`glm_host.cu:1095-1098`). The `p0 == 0` / `rq.text[-1]` read is gone; the chain's text reads now
  stand inside the documented contract (text holds the tokens fed before the anchor, so its size is at least
  `p0 + keep`).
- **M-3 (no cells / max_ctx bounds check in the window)** - fixed: every window row is refused past the
  conversation's cells with the same `host_step_fits(r.pos + width - 1, ...)` `host_begin` uses
  (`glm_host.cu:783-786`; `include/saguaro/core/glm_host_rules.hpp:15`).
- **M-4 (destroy path leaked every drafts-on buffer)** - fixed: `~Glm5Model` calls `host_draft_free()` beside
  `host_free()` (`src/core/glm_model.cu:581`); `host_free()` deletes the per-lane `HostWin` objects
  (`glm_host.cu:575-577`); `host_draft_free()` frees the commit's replay scratch `fast_->rep` as well as the
  `hw_*` / `hd_*` buffers and events (`glm_host.cu:702-707`).
- **L-1 (output spans unchecked)** - fixed: `host_draft_run` validates `out.n.size() >= reqs.size()` and
  `out.tokens.size() >= reqs.size() * stride` before writing, zeroes every `out.n[i]` on entry, and clamps the
  per-request `want` to `stride` (`glm_host.cu:1062-1069`, `:1091`) - the shape nemochonk's `draft_rows` uses.
- **L-2 (async mark from a stack `HostMark`)** - fixed: the commit's position mark goes with a synchronous
  `cudaMemcpy` (`glm_host.cu:1015-1022`), the file's convention for a stack mark.
- **L-3 (window failure paths left the states unmarked)** - fixed: both failure paths run `mark_none`, writing
  the `{magic, -1}` mark to every row's state on every part and setting `host_failed_`, as `host_settle` does
  for a failed step (`glm_host.cu:897-913`, called at `:916` and `:927`).
- **L-4 (dead `lc`)** - fixed: removed from `host_win_issue`.
- **L-5 (dead `scratch/` pointer in the report)** - fixed: the report's HIP paragraph now names the reproducible
  configure command and which changed files have a HIP part (REPORT "Built and checked").

## The family half and the integration - checked

- **The port is real, not a wrap**: `GlmDrafter` (`models/glm/glm_model.cpp:88-119`) is a `spec::ModelDrafter`
  over the engine's fresh `host_draft_run` chain (the old program's `mtpw_draft_queue` is never called from the
  host path; `mtpw_cache_rows`' shared cache-fill is host-aware via `rb.pool`, `src/core/glm_mtp_rows.cu:938-943`),
  and it lands on the shared `Model` interface the host loop already drives - `propose` / `begin` / `finish` /
  `keep` at `runtime/sched/src/host_loop.cpp:1883/1942/1968/2034`, `--draft` into `ModelConfig::draft` and the
  loop's `max_draft` at `app/model_host/host_main.cpp:855/1217`. Neither needed an edit. `GlmModel::drafter()`
  (`glm_model.cpp`) is built in `bind` only with `m.drafts > 0`; the loop captures it after bind
  (`host_main.cpp:1049` before `:1282`), so the drafter is never null-when-it-should-not-be.
- **Widths**: the loop's step width W is 1 or 1 + the drafts, never between - `GlmDrafter::propose` gives a row
  that can only draft short of the window `max_drafts = 0` (`glm_model.cpp:105`), the engine always drafts exactly
  `host_drafts_` per reached request (`glm_host.cu:1152`'s chain runs `want` steps), and `widths_.choose` never
  runs for this family because `width_by_cost()` is false (default, `include/saguaro/model/model.hpp:433`) so
  `fixed_draft` is true (`host_main.cpp:1218`). `begin` refuses any other W (`glm_model.cpp:298-304`), and the
  engine's `host_window` requires every row at `host_draft_width()` (`glm_host.cu:879-882`); the family's cap
  `min(cfg.draft, kStepRows - 1)` equals the engine's `rows_max() - 1` clamp on the host's path (both 7;
  `glm_pack.hpp:164-172` says so). A drafter failure hands back no drafts and the loop decodes without them
  (`host_loop.cpp:1906`) - a drafter error ends no answer, as the plan requires.
- **The anchor convention holds**: the record's `p0 + keep` equals the next step's row position - the loop pushes
  cells `0..a` to `fed` (so `fed.size()` = `p0 + kept` after a window that kept `kept`) and drafts at
  `r.row.pos` (`glm_model.cpp:104`); the engine's check is `rec.p0 + rec.keep != rq.anchor -> no drafts`
  (`glm_host.cu:1095-1098`), and a mismatch costs speed only (the window still verifies, `accepted_prefix`
  rejects). The kept-cells caps in the loop either end the chat or keep all `a + 1` cells, so the mark and `fed`
  cannot disagree on a live conversation.
- **Feature OFF is unchanged**: no caller of `host_drafts()` exists with a non-zero value unless the config asks
  for drafts; every new engine branch is gated `host_drafts_ > 0` (`fast_setup`'s host branch,
  `glm_fast_path.cu:1777-1786`; `mtpw_window` / `mtpw_kin_offset`, `glm_mtp_rows.cu:116-133`; `host_open`'s
  record layout; `host_bind`'s gate); the family still forces `SAGUARO_GLM_NO_MTP=1` with drafts off
  (`glm_model.cpp:174-185`); `describe_placed` with `drafts = 0` clears `caps.drafts` and declares the three parts
  as before (`glm_pack.hpp:425-426`), and `glm_draft_test` checks the off declaration is the one the family made
  before (its first block). `bind`'s load line prints the byte-identical "drafts off" when off. `keep` on a
  width-1 step is a no-op (`host_commit` returns true with no window under way, `glm_host.cu:1038-1041`), so the
  loop's extra `keep` call changes nothing with drafts off.
- **Locks / threads / stdout**: the new state (`host_win_`, `host_draft_`, `hw_*`, `hd_*`) is unprotected, as the
  existing host path is (`host_lane_` likewise) - the host loop's one thread drives `propose` / `begin` / `finish`
  / `keep`, and the window runs to completion within its call, so there is no nested acquire and no cross-thread
  race to introduce. The only new output is the load line (above) and error strings returned, never printed per
  step; no stdout line interleaving is introduced. The single-threaded assumption is stated for the card runs
  (FIX-REPORT's closing paragraph).
- **The test exercises the change**: `models/glm/tests/glm_draft_test.cpp` (38 checks) checks the fixed part's
  record arithmetic re-derived from the geometry, the fourth ("drafter") part, the block's pooled keys' extra
  indexer run on the NextN card alone (single- and multi-card), the working buffers booked against the pool's
  spare, the refusal of a last card without a DSA layer, the width cap, and the drafts-off declaration - and I
  proved above it fails 18/38 with the family files reverted.
- **Generated file, paths, secrets**: `serve/qfn_engine.py` is not touched (nothing under `serve/` is in the
  diff); no path outside the repo and no secret appears in any added line.

## Plan conformance

The plan is prose, not numbered; each required item below is quoted or summarised from PLAN-glm-draft-144.md (and
the unit-4 document and ref/RULES.md it makes binding). Round 1's table is carried over with the statuses it
earned after `344296d86d`, `fec9158eb3`, `3c3a234cbf`, `0cd9c39103`, `4616372d18`, `c483168159`, `92daa5f572`.

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | CPU build and tests of the change | done (I rebuilt the changed objects with nvcc 13.1 arch 90 - clean; ran glm_spec_test ok, glm_host_pack_test 78/0, glm_mem_route_test ok, glm_draft_test 38/0) |
| 2 | CUDA compile of the changed files | done (`maya_engine` + `glm_model` + the three test targets, `-j 6`, clean; the two warnings are the pre-existing `glm_fast_path.cu` ones) |
| 3 | HIP compile of the changed files | done (`-fsyntax-only` on the five changed files the HIP build compiles via the configure's compile_commands.json, ROCm clang++ gfx1201 - all clean; the headers have no entry and are covered by those TUs; the test is not in the HIP build) |
| 4 | NO card, no model start | done (no GPU run; the card runs are listed for the manager, REPORT "Card runs") |
| 5 | "a REAL port. The part moves onto the shared code (runtime/, app/model_host, serve/)" | done (`fec9158eb3`: the family half lands on the shared `Model` interface - `GlmDrafter` / `drafter()` / `begin` / `keep` - which `runtime/sched/src/host_loop.cpp:1883/1942/1968/2034` and `app/model_host/host_main.cpp:855/1217` already drive, so those files needed no edit; the old program's loop is never called or wrapped) |
| 6 | "the old program's loop is never called or wrapped for it" | done (`host_draft_run` is written fresh over the NextN block, `glm_host.cu:1050-1206`; `mtpw_draft_queue` is not on the host path; the old program keeps its own values, `glm_mtp_rows.cu:116-133`) |
| 7 | "Reference for how a family does it: models/nemochonk, models/glimmer, models/qfn (quote file:line in the report)" | done (REPORT "How a family does it": nemochonk nc_model.cpp:145-157/:243/:2849 with its span checks :2852-2854, glimmer glm_model.cpp:361-466/:3027 with the per-request drafter part :423-428 and turn-off-on-error :374-383, qfn mtp.hpp:43/:58/:612 - I re-read all three, the quotes hold) |
| 8 | "The old program (saguaro-glm) keeps working unchanged and stays the default" | done (drafts off is the default - `ModelConfig::draft` -1; the family still forces `SAGUARO_GLM_NO_MTP=1` with drafts off; every new engine branch is gated `host_drafts_ > 0`; the off declaration is byte-identical, checked by the test) |
| 9 | unit 4: "the window's record in the chat's fixed part" | done (engine: `rec_bak`/`rec_kin`/`mtp_ik`/`mtp_ig`/`hx` laid out in the fixed part, `glm_host.cu:156-186`, sized by `host_part`, `:39-70`; family: `fixed_bytes` books the same arithmetic, `glm_pack.hpp:179-201`, checked by the test) |
| 10 | unit 4: "the replay up to what was kept" | done (engine: `host_win_commit` mirrors `mtpw_commit_part`'s batched replay, `glm_host.cu:938-1036`; the head_dim-128 guard round 1 asked for is in, `:742-748`) |
| 11 | unit 4: "the NextN rows as a fourth part" | done (`glm_pack.hpp:450-455`: `describe_placed` declares the fourth ("drafter") part on the card holding the NextN block and sizes that card's indexer part one run more; `glm_model.cpp:67-74`: `row_regions` hands the fourth part's regions to the engine; the test checks single- and multi-card) |
| 12 | unit 4: "Model::drafter()" | done (`glm_model.cpp:88-119` `GlmDrafter` over `host_draft_run`, `GlmModel::drafter()` built in `bind` with drafts on; the anchor is the record's position, the engine's convention) |
| 13 | "widths, sampling and acceptance are the HOST's, nothing of the old draft loop" | done (the engine's window leaves sampling to the host - `rows_head` with a null sampler, `glm_host.cu:841`; the loop picks, accepts and keeps; the drafter proposes only) |
| 14 | "A drafter error never ends an answer" | done (round-1 M-2 fixed: `keep < 1` is no record and a failed window records nothing, `glm_host.cu:930-934`, `:1095-1098`; a `propose` failure is carried by the loop as "decoding without drafts", `host_loop.cpp:1906`; the window's failure paths mark the states, `:897-913`) |
| 15 | "Must hold: same tokens with drafts on and off (greedy), one seed = one text, two chats, a chat parked in mid-answer" | for the manager (the plan's own card-run boundary - no card here; the exact commands are in REPORT "Card runs"; the picker's per-position plain draw makes greedy-equality hold by construction, host_loop.cpp:1227-1230, and the window rejects any wrong draft at `accepted_prefix`) |
| 16 | "Tests: the family's fake-card tests" | done (`glm_host_pack_test` 78/0 re-run; the new `glm_draft_test` 38/0) |
| 17 | "plus one that FAILS without your change (prove it: take the change out, show the failure)" | done (`3c3a234cbf`; I proved it independently: family files reverted to `563f2484e7` -> 18 of 38 fail, exit 1; restored -> 38/0) |
| 18 | "Commit per step" | done (`de8c10a52f`, `344296d86d`, `fec9158eb3`, `3c3a234cbf`, `0cd9c39103`, the report commits - each its piece; nothing pushed, the manager's) |
| 19 | "update the state in the engine's docs/design/*-ON-HOST.md" | done (`0cd9c39103`: the table's "open (unit 4)" -> "MTP: card (unit 4); DFlash: open", unit 4's "not started" -> "Done, CPU-tested; card" with what landed) |
| 20 | REPORT: "done / not done (honest)" | done (both halves done and built and CPU-tested; the known gaps are stated, REPORT "Known gaps") |
| 21 | REPORT: "new card memory booked in the plan" | done (REPORT "Memory booked": per-conversation `rec_bytes`/`mtp_ring_bytes`/`hx_bytes`, the fourth part's cells, the block's pooled keys' run, the working buffers against the pool's spare; exact figures need the real header - disclosed) |
| 22 | REPORT: "the exact card test commands" | done (REPORT "Card runs": the four invariants with `--draft 0` / `--draft 7` / `--seed`, `--pick card`, `--draft-fixed`) |
| 23 | REPORT: "known gaps" | done (REPORT "Known gaps": per-conversation draft chain not batched, the anchor convention, the lifecycle wired into the destroy path) |

Required items: all done. Nothing was deferred by the coder; #15 is the plan's own card-run boundary (the
manager's), listed in both reports with the exact commands. No test was changed from "answered" to
"refused/fails" and no assertion was weakened - the diff adds one test file and its CMake target, and changes no
existing test. `serve/qfn_engine.py` (the generated file) is not touched.

## Findings

### Nits (documentation only - mergeable as they stand)

**N-1. `HostDraftOut`'s comment says the tokens past a request's count are `-1`; the engine leaves them
untouched.** `include/saguaro/core/glm_model.hpp:221-222` ("out.tokens[i * stride + j] the drafts of req i (-1
past its count)") - `host_draft_run` zeroes every `out.n[i]` on entry and writes `out.tokens` only for `j <
out.n[i]` (`src/core/glm_host.cu:1069`, `:1195-1198`); the region past a count keeps whatever the caller's buffer
held (the loop's is zeroed at allocation and read only up to `out.n[i]`, `host_loop.cpp:1890-1894`). No
functional impact - the contract the loop relies on (read `[0, n)`) is honoured - but the comment describes a
sentinel the engine never writes. One word of comment would make it true.

**N-2. FIX-REPORT's M-2 line says the text-length guard "now covers every read"; for `keep == 1` the chain's
read stands on the contract, not on the guard.** `src/core/glm_host.cu:1121-1126` checks `p0 + keep >
rq.text.size()` only inside `if (keep > 1)`; the `keep == 1` chain read `rq.text[p0]` (`:1135`) is safe because
the request's contract is that `text` holds the tokens fed before the anchor (so its size is at least
`p0 + keep >= p0 + 1`) and every in-tree caller passes `rec->fed`, whose size is the anchor - but the claim in
FIX-REPORT ("The text-length guard now covers every read", FIX-REPORT.md:58) overstates what the code checks.
The round-1 bug itself (`keep == 0` reading `rq.text[p0 - 1]` at `p0 == 0`) is genuinely fixed by the `keep < 1`
skip. A one-line comment at `:1135` noting the contract would settle it.

## No BLOCKED.md

Every round-1 ground is done; the two nits above are documentation the coder may fold in or leave. Nothing here
is a manager action, a missing tool or file, or a scope decision - so no BLOCKED.md is written.

## Card runs left to the manager (none run here - no GPU)

The four plan invariants (same tokens with drafts on/off greedy, one seed = one text, two chats, a chat parked
mid-answer) and the `--pick card` / `--draft-fixed` checks need a card with the GLM-5.3-Flash pack; the report
lists the exact commands (REPORT "Card runs"). The feature is reachable only with `--draft N` on a pack carrying
the NextN block, and the engine's window/draft code rests on the host loop's one thread - worth stating when the
family's host loop is exercised on a card.