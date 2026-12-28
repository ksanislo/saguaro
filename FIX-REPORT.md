# FIX-REPORT-glm-draft-144 — the review's findings, each mapped to the change

Task: fix every FIX-FIRST finding and the cheap nits in `./REVIEW-RESULT.md` (the review of this branch against
`./PLAN-glm-draft-144.md`), commit each fix, and this report.  Rules: `./ref/RULES.md`.  No GPU was used:
every check below is a build, a `-fsyntax-only`, or a CPU-only test.  The card runs are listed at the end for
the manager.

Verdict on the review: **every FIX-FIRST ground and every MEDIUM / LOW finding is fixed here.**  Nothing was
deferred; nothing is blocked (no `BLOCKED.md`).  The four card invariants are the plan's own card-run boundary
(the review's #15, "the manager's"), so they are listed, not run.

## What I ran (no GPU, no model start - the cards serve other work)

- **CUDA build of the touched targets**: `cmake --build build --target maya_engine glm_model glm_draft_test
  glm_host_pack_test glm_spec_test glm_mem_route_test -j 6` (nvcc 13.1, `CMAKE_CUDA_ARCHITECTURES=90`,
  Release, `nice -n 10`) — clean; the only warnings are the two pre-existing `glm_fast_path.cu` ones the
  report names (#549-D, #177-D), in code this change does not touch.
- **HIP `-fsyntax-only` of the changed files**: through the commands in the HIP configure's
  `scratch/hip-syntax/configure/compile_commands.json` (ROCm clang++, gfx1201, the entry's own flags, nothing
  added), via `scratch/hip_check_changed.py` — the five changed files the HIP build compiles (`src/core/
  glm_host.cu`, `glm_model.cu`, `glm_mtp_rows.cu`, `glm_fast_path.cu`, `models/glm/glm_model.cpp`) are **all
  clean**.  The shared headers (`include/saguaro/core/glm_model.hpp`, `models/glm/glm_model.hpp`,
  `glm_pack.hpp`) have no compile entry of their own and are covered by those TUs; `glm_draft_test.cpp` is
  not in the HIP build (the configure does not build tests).  No changed file the HIP build compiles lacks a
  check.  (The configure was run once with `tools/hip_syntax_check.py --rocm <rocm-7.1-syntax> --ggml
  <llama.cpp-3cf03257> --arch gfx1201`; its 668-file sweep is the integration's to run once - this run
  checked the changed files only.)
- **CPU-only test modules the plan names, one at a time**: `glm_spec_test: ok`, `glm_host_pack_test: 78
  checks, 0 failed`, `glm_mem_route_test: ok`, `glm_draft_test: 38 checks, 0 failed`.
- **The test that fails without the change, proven**: with the family files reverted to `563f2484e7`,
  `glm_draft_test` fails 18 of its 38 checks (exit 1); restored, 38/0 (commit `3c3a234cbf`).

## Plan-conformance grounds (the FIX-FIRST verdict)

| # | review item | what I changed |
|---|-------------|----------------|
| 5 | "a REAL port. The part moves onto the shared code (runtime/, app/model_host, serve/); the old program's loop is never called or wrapped for it" | The family half lands in `models/glm/glm_model.cpp` + `glm_pack.hpp` (commit `fec9158eb3`): the GLM Model now implements the shared `Model` interface the host already drives - `drafter()` (a `GlmDrafter` over the engine's `host_draft_run`, a fresh chain over the NextN block, **not** a wrap of the old `mtpw_draft_queue`), `begin` routing a width the window holds to `host_window`, `keep` replaying the kept rows through `host_commit`.  `runtime/sched`'s host loop already drives `propose`/`begin`/`finish`/`keep` (`host_loop.cpp:1883/1942/1968/2034`) and `app/model_host` already passes `--draft` into `ModelConfig::draft` and the plan's demand (`host_main.cpp:855/1217`), so neither needed an edit - the part moves onto the shared code path through the family's Model, and the old program's loop is never called. |
| 7 | "Reference for how a family does it: models/nemochonk, models/glimmer, models/qfn (quote file:line in the report)" | Added to `REPORT-glm-draft-144.md` (*How a family does it*): nemochonk's `NcDrafter` (`models/nemochonk/model/nc_model.cpp:145-157`, `:243`, `draft_rows` `:2849` with its span checks `:2852-2854`), glimmer's `GlimmerDrafter` (`models/glimmer/glm_model.cpp:361-466`, `drafter()` `:3027`, the per-request drafter part `:423-428`, turn-off-on-error `:374-383`), qfn's `MtpDrafter` (`engines/qfn/include/saguaro_qfn/core/mtp.hpp:43`, `bind_kv` `:58`, `drafter()` `:612`). |
| 11 | "the NextN rows as a fourth part" | `glm_pack.hpp`: `describe_placed` declares the fourth (`"drafter"`) part on the card holding the NextN block (one latent row a position, `kv_row_bytes(g)` a cell) and sizes that card's indexer part one run more (the block's pooled keys, `pool_row_bytes(g)` a cell); `fixed_bytes` books the window's record.  `glm_model.cpp`: `regions()` hands the fourth part's regions to the engine.  (`glm_spec.hpp` already declared the `"drafter"` `StatePart`; the placed spec follows the trunk's placement - no change needed there.) |
| 12 | "Model::drafter()" | `glm_model.cpp`: `GlmDrafter` (a `spec::ModelDrafter`, `kind() = mtp`, `max_drafts()` = the engine's clamped width, `propose` over `host_draft_run`) and `GlmModel::drafter()`; built in `bind` when the config wants drafts.  The drafter hands the engine the anchor's **position** (`rec.p0 + rec.keep`), the engine's convention. |
| 14 | "A drafter error never ends an answer" (M-2) | Engine, `glm_host.cu`: `host_draft_run` treats `keep < 1` as no record (skip), and a failed window records nothing and marks the states (see M-2 / L-3 below), so no anchor ever stands on an uncommitted window and the out-of-span read is gone.  The family's `GlmDrafter::propose` returns a failure the host loop carries as "decoding without drafts" (`host_loop.cpp:1906`). |
| 17 | "plus one that FAILS without your change (prove it: take the change out, show the failure)" | `models/glm/tests/glm_draft_test.cpp` (38 checks, CPU-only) + its CMake target (commit `3c3a234cbf`).  Proven: family files reverted to `563f2484e7` -> 18 of 38 checks fail (exit 1); restored -> 38/0. |
| 19 | "update the state in the engine's docs/design/*-ON-HOST.md" | `docs/design/GLM-ON-HOST.md` (commit `0cd9c39103`): the table's "MTP / DFlash drafts ... open (unit 4)" -> "MTP: card (unit 4); DFlash: open", and unit 4's "About 900 lines, not started" -> "Done, CPU-tested; card" with what landed. |

The other plan-conformance items (#1-#4, #6, #8-#10, #13, #16, #18, #20-#23) the review already marked done;
#15 (the four card invariants) is the plan's own card-run boundary - listed at the end, not run here.

## MEDIUM findings

- **M-1 - the window/commit lacked the `kda_head_dim == 128` guard.**  Fixed in `host_win_ok`
  (`src/core/glm_host.cu`): a part with recurrent layers and `kda_head_dim != 128` is refused ("the verify
  window's KDA replay is built for a KDA head_dim of 128"), as the program's `mtpw_commit`
  (`glm_mtp_rows.cu:813-816`) and the kernels (`glm_fast.cu`'s `kda_rec`/`kda_layers`) already do - so a
  non-128 model refuses instead of leaving the states and the position mark silently disagreeing.  (Latent
  for GLM-5.3-Flash, which is 128.)
- **M-2 - a `keep == 0` record passed the anchor check and read out of span.**  Fixed in `host_draft_run`:
  `keep < 1` is treated as no record (skip), and `host_window` records the window only **after** its
  stream-sync succeeds - a failed window records nothing.  The text-length guard now covers every read.
- **M-3 - `host_window` had no cells / max_ctx bounds check.**  Fixed in `host_win_issue`: every window row
  is checked with `host_step_fits(pos + width - 1, cells, max_ctx)` (the same refusal `host_begin` makes for
  a step's one row), so a window past the conversation's cells is refused rather than writing DSA rows
  outside its regions.
- **M-4 - the destroy path leaked every drafts-on buffer.**  Fixed: `~Glm5Model` (`glm_model.cu`) calls
  `host_draft_free()` beside `host_free()`; `host_free()` deletes the per-lane `HostWin` objects;
  `host_draft_free()` frees `fast_->rep` (the commit's replay scratch) as well as the `hw_*` / `hd_*` buffers
  and events.

## LOW / nits (all cheap, all fixed)

- **L-1 - `host_draft_run` did not bounds-check the caller's output spans.**  Fixed: it validates
  `out.n.size() >= reqs.size()` and `out.tokens.size() >= reqs.size() * stride` before writing, zeroes every
  `out.n[i]` on entry (so a mid-batch `break` leaves the later requests at 0, not untouched), and clamps the
  per-request `want` to `stride` - as nemochonk's `draft_rows` does (`nc_model.cpp:2852-2854`).
- **L-2 - `host_win_commit` wrote the position mark with `cudaMemcpyAsync` from a stack `HostMark`.**  Fixed:
  the mark now goes with a synchronous `cudaMemcpy`, the file's convention for a stack mark (`host_unbind`
  `glm_host.cu:273`, `host_settle` `:484`); the async-mark convention is a pinned buffer (`host_begin`'s
  `P.now`), which this is not.
- **L-3 - `host_window`'s failure paths did not mark the conversation's states.**  Fixed: both failure paths
  (a failed `host_win_issue`, a failed stream-sync) call a `mark_none` that writes the `{magic, -1}` mark to
  every row's state on every part (as `host_settle` does for a failed step) and sets `host_failed_`, so a
  mid-window device error cannot leave the states advanced while the mark stays at the old position.
- **L-4 - dead code.**  Fixed: the unused `const HostConv& lc = convs.back().front();` and its `(void) lc;`
  are removed from `host_win_issue`.
- **L-5 - the report pointed the manager at an uncommitted `scratch/` file.**  Fixed: `REPORT-glm-draft-144.md`
  now names the reproducible configure command (`tools/hip_syntax_check.py ...`) instead of the dead
  `scratch/hip-syntax/configure/compile_commands.json` pointer, and states which changed files have a HIP
  part and which do not.

## Card runs left to the manager (none run here - no GPU)

The feature is reachable only on a card with a pack that carries the NextN block.  The four plan invariants
(`ref/RULES.md`: switches off until measured) and the `--pick card` / `--draft-fixed` checks:

```
# drafts OFF (the switch's other half - the reference)
saguaro-model --family glm --pack <glm5.3-flash pack> --draft 0  --pick card <prompt>  > off.txt
# drafts ON, greedy
saguaro-model --family glm --pack <glm5.3-flash pack> --draft 7  --pick card <prompt>  > on.txt
diff off.txt on.txt                        # same tokens with drafts on/off (greedy)
# one seed = one text
saguaro-model ... --draft 7 --pick card --seed 1 <prompt> | sha256sum   # twice, equal
# two chats at once, and a chat parked mid-answer (park / restore keeps the record in its fixed part)
```

`--pick card` checks the picks on the card; `--draft-fixed` fixes the width.  The family's CPU fake-card
tests (`glm_host_pack_test`, `glm_draft_test`) cover the plan without a card.  The single-threaded assumption
the engine's window/draft code rests on (the host loop's one thread drives `begin`/`finish`/`keep` and the
drafter's `propose`) is worth stating when the family's host loop is exercised on a card.

## Commits (this run)

- `344296d86d` glm host: the review's engine fixes (M-1..M-4, L-1..L-4) + the `host_drafts()` read-back.
- `fec9158eb3` glm family: the drafts' half - the plan books the record and the fourth part, the Model serves them.
- `3c3a234cbf` glm family: the test that fails without the drafts' plan (shown to fail, then pass).
- `0cd9c39103` docs: GLM-ON-HOST unit 4's state (done, CPU-tested; card).
- `4616372d18` REPORT-glm-draft-144: the family half done, the reference quotes, the HIP paragraph.
- (this report) - `FIX-REPORT.md`.