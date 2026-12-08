# FIX-REPORT - kvp-ling (review of `REVIEW-RESULT.md` against `PLAN-kvp-ling.md`)

Verdict addressed: **FIX-FIRST**. This report maps every finding in `REVIEW-RESULT.md` to what was changed (or why
not). Code fix committed as `3b87eb082` (named paths `src/ling/ling_model.{cu,hpp}`, `src/ling/ling_main.cu`; no
attribution lines). No GPU was run - the GPU code was compile-verified only (`nvcc --compile`), and the GPU tests are
left to the manager (listed at the end).

The HIGH and MEDIUM fixes are one commit because both live inside `kv_drop_conv` / the elastic K/V grow path and are
one coherent change to the relief walk's correctness; the LOW items are report-accuracy notes (see below).

---

## HIGH - the relief walk drops a parked conversation's K/V, but the serve loop's reuse path then trusts the
## dropped rows and answers from garbage

**Fixed.** The drop is now visible to the admission path, and the reuse path can no longer run against a
conversation whose device rows were unmapped.

What changed (`3b87eb082`):

1. **`Gpu::kv_evicted`** (`src/ling/ling_model.hpp`, next to `kv_backed`) - a per-conversation flag, sized with
   `kv_backed` in `kv_reserve_gpu` (`src/ling/ling_model.cu:382`). `kv_drop_conv` sets
   `gp.kv_evicted[conv] = 1` when it unmaps a parked conversation's trunk rows (`src/ling/ling_model.cu:556`).
2. **`Model::kv_conv_evicted(int conv)` / `Model::kv_conv_clear_evicted(int conv)`** (public,
   `src/ling/ling_model.hpp:232-233`; impl `src/ling/ling_model.cu:560-578`). A conversation's span can sit on
   several GPUs, so the admission path asks the Model, not one Gpu: `kv_conv_evicted` is true once **any** GPU has
   dropped the conversation; `kv_conv_clear_evicted` clears it on every GPU.
3. **The serve loop refuses the reuse path for an evicted conversation** (`src/ling/ling_main.cu:1876-1883`). The
   reuse branch (`a.reused = cv.tokens.size()`, which trusts the host-side token state as standing in the device
   rows) now also requires `!model.kv_conv_evicted(pick)`. An evicted conversation falls to the existing
   snapshot-restore / reset branch, which re-backs and re-writes the rows before the read starts.
4. **The eviction is cleared after the fallback** (`src/ling/ling_main.cu:1915-1918`): the restore writes the rows
   and the reset stands the state at 0 for the prefill to write from, so the host state stands in the device rows
   again and `kv_conv_clear_evicted(pick)` runs for every GPU the span touched.

The relief walk's log line and comment no longer claim the dropped rows "are on disk and re-back when it is bound
again" (`src/ling/ling_model.cu:463-478`); they now say the trunk rows are unmapped and the admission path will
re-restore the conversation before reuse. This is the review's point that the rows live in VRAM and reach disk only
through the snapshot mechanism, which the reuse path never consults.

**Feature OFF is unchanged.** The whole relief walk sits inside `kv_back_gpu`, which returns at
`src/ling/ling_model.cu:391` when `!elastic_kv_`; `kv_drop_conv` has no other caller. The two new serve-loop calls
are no-ops with the switch off: `kv_reserve_gpu` (the only place `kv_evicted` is sized) runs only under
`elastic_kv_` (`src/ling/ling_model.cu:1477`), so `kv_evicted` is empty and `kv_conv_evicted` returns false /
`kv_conv_clear_evicted` does nothing. The reuse-path condition and the fallback are byte-for-byte the old behaviour
when the flag is false.

---

## MEDIUM - the dropped drafter pair is not restored by any restore point

**Fixed.** `kv_drop_conv` no longer drops the MTP drafter pair (`src/ling/ling_model.cu:535-542`).

The review asked to confirm whether the drafter re-derives its context from the trunk on the next draft. It does
**not**: `mla_decode` reads the whole `lat`/`k_pe` history (`src/ling/ling_model.cu:3314-3315`, `o_.ctx` rows), and
`mtp_draft` re-derives only the last `MtpWeights::kRing` (=256) positions (`src/ling/ling_model.cu:6348`). So
dropping the drafter pair would leave a restored conversation drafting from unmapped VRAM - wrong drafts, silently.
`save_kda_snapshot` / `restore_kda_snapshot` iterate `c.n_layers` only and never touch the MTP block, so there is no
restore point to bring the pair back.

The fix keeps the pair: `kv_drop_conv` skips the two regions at the end of the conversation's span
(`[kv_drafter_reg + conv * kv_rpc, +2)`, where `reserve_span_multi` lays each conversation's drafter pair last). The
pair is one layer beside the trunk's many MLA layers, so the relief walk gives up almost nothing by keeping it. The
REPORT's "its drafter pair included" (`REPORT-kvp-ling.md:60-61`) is now accurate in the safe direction - the pair
is **not** dropped, so it does not need a restore point.

---

## LOW - report/plan mismatches worth correcting in the REPORT

These are accuracy notes about `REPORT-kvp-ling.md`, not engine bugs. They are recorded here rather than by editing
`REPORT-kvp-ling.md`, because the task's plan says "never commit REPORT/PLAN files" and that report is the historical
record of the original change. The code-side half of the second nit is fixed in `3b87eb082`.

1. **"No CPU test module run. The plan names none" (`REPORT-kvp-ling.md:158-161`).** True that the plan names no
   test module, but the report should say `tests/ling_unit_test.cpp` was considered and why it does not cover the
   relief walk. It does not: that module includes `ling_elastic.hpp` / `ling_conv_pick.hpp` / `ling_restore.hpp` /
   `ling_serve_wire.hpp` (reservation arithmetic, the pick rule, the restore and wire logic) and never includes
   `ling_model.hpp`, so it never sees `Gpu`, `kv_back_gpu`, `kv_drop_conv` or the relief walk - all of which are
   exercised only on a GPU. This fix touches none of the headers the unit test includes, so the unit test is
   unaffected by it. (No test module was run here: the plan names none, and the relief walk is GPU-only.)

2. **The relief walk's stated order "cheapest to refetch first" (`REPORT-kvp-ling.md:46-52`).** The code evicts
   parked conversations in slot order `s = 0..N` with no cost ordering (`src/ling/ling_model.cu:470`). Harmless
   today - every parked span costs the same to re-back - but the report overstates it. The code comment now says
   "in slot order - every parked span costs the same to re-back, so there is no cheaper one to prefer"
   (`src/ling/ling_model.cu:463-466`). The report's "cheapest to refetch first" remains accurate only at the level
   of "parked conversations before the expert VRAM pool", not within the parked conversations.

---

## Checks re-run after the fix

- **Compile (no GPU run):** `nvcc -std=c++20 --compile -gencode arch=compute_75,code=sm_75` over
  `src/ling/ling_model.cu` and `src/ling/ling_main.cu` with the build's own flags
  (`-I/usr/local/cuda-13.1/include -Iinclude -Isrc/ling -Isrc/hy4 -Isrc/ds4 -Isrc/mm3 -Isrc/kernels/cuda
  -Ithird_party/ggml -DMAYA_DS4_IQ_ONLY -DDS4_IQ_MIN_FORMS -DMAYA_LING_SWIGLU`) - **exit 0, no warnings**. Objects
  in `scratch/kvp-ling/` (gitignored).
- **Feature OFF unchanged:** see the HIGH section - the relief walk is inside `kv_back_gpu`'s `!elastic_kv_` early
  return, and the two new serve-loop calls are no-ops when `kv_evicted` is empty.
- **Locks/threads/stdout:** no new lock is acquired; the one changed log line is still a single
  `fprintf(stderr, ...)` - stderr, not the stdout `PP`/`DONE` wire.
- **Generated file:** `serve/qfn_engine.py` untouched (the diff touches only `src/ling/ling_model.{cu,hpp}` +
  `src/ling/ling_main.cu`).
- **Paths/secrets:** no paths outside the repo, no secrets; scratch artifacts are gitignored.
- **Commit hygiene:** named-path commit (`git add` of the three changed files, never `-A`), no attribution lines.

---

## GPU tests left to the manager (not run here - the cards serve other work)

- **`scratch/kvp-ling/run.sh`** (drives `scratch/kvp-ling/kvp_check.py`): N conversations at large context, checks
  the relief-walk log line and the absence of refusals/truncations. Per the HIGH finding, a passing run does **not**
  by itself prove correctness - before this fix the reuse path could produce wrong answers with no refusal or
  truncation. The manager should additionally verify **answer content** after an eviction has fired: a continuation
  that must match the prefix (e.g. a prompt whose answer is determined by its prefix), on a conversation whose next
  turn lands back on its own slot after the relief walk dropped it.
- The relief-walk log line is the evidence the rule fired; its absence is not a failure on its own (the K/V may have
  fit without it).

## CPU tests

None run: the plan names no test module, and the relief walk is exercised only on a GPU. `tests/ling_unit_test.cpp`
is the repo's CPU test for this area but does not cover the relief walk (see LOW item 1); this fix touches none of
the headers it includes.