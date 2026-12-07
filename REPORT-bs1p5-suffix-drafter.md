# REPORT-bs1p5-suffix-drafter

Plan: PLAN-bs1p5-suffix-drafter.md, item 5 - port basalt's suffix-drafter work (github.com/jesdga95/basalt, MIT)
into src/spec/suffix_drafter.cpp: the 8-gram index, the dirty reset, the incremental sync; a unit test of the
drafter's proposals; a note of the acceptance it should change for the manager's card A/B. Base: saguaro/dev
(0c4602e87). No GPU touched; the card rows below stay with the manager.

## What changed

Three basalt spec commits ported into the maya copy of the drafter (include/maya/spec/suffix_drafter.hpp,
src/spec/suffix_drafter.cpp), adapted to this tree's growing tables (PLAN-ds4-elastic):

1. **8-grams (basalt 97bf1f16)** - a second table `long_` keyed by the last `LONG_ORDER = 8` tokens
   (`long_key_at`), appended beside the trigram table from end >= 7. `propose()` now checks the candidates of both
   slots and takes the longest match (the long slot's first, most recent on ties). Effect: in a long context an old
   source of a quoted file keeps its slot in the 8-gram table after the trigram table's few slots fill with later
   repeats of a common trigram, so the drafter proposes the longer, older match instead of a short recent one.
   Basalt's measurement (its commit message): Qwen3.8-27B, one card, 33K-token context, file edits - 11.5 -> 13.7
   and 12.4 -> 14.5 tokens per window, 518 -> 595 and 555 -> 626 tok/s (ABBA, RTX 5090 at its 400 W limit);
   contexts of 1-3K tokens within noise; greedy output identical on 13 requests.
2. **The dirty reset (basalt d7558e4e)** - every slot a fresh insert takes is recorded in `dirty_` (index, long
   table flagged with `kLongBit`); `reset()` clears only those slots instead of filling both tables whole, so a
   request's reindex costs what the history wrote, not what the tables could hold.
3. **Incremental sync (basalt f790236b)** - `SuffixDrafter::sync(tokens, n)`: when the current history is a prefix
   of `tokens` it appends only the new tail (the index already holds the prefix), else it resets and appends whole.
   Plus the commit's constructor fix: `max_match_` clamps to the *clamped* `min_match_` (a `min_match < 3` drafter
   used to get `max_match_ = max(raw min_match, max_match)`, which could sit below `min_match_` and propose nothing).

Adaptations to this tree (basalt's tables at those commits were fixed-size; ours grow - PLAN-ds4-elastic):

- Both tables start at 65536 slots (4 MB together) and double together as the history fills them, up to the
  constructor's cap; the doubling trigger watches both fill counts (`filled_`, `filled_long_`).
- `grow()` replays the whole history into both tables in order - every key ends holding its WAYS most recent
  positions, the same contents the fixed tables of that size would have had - and re-flags `dirty_` (the old
  tables' slot indices are gone with them).
- `find_slot` takes the table as a parameter (basalt's shape) and keeps this tree's `fresh` out-parameter for the
  fill counts; `push()` (basalt's) replaces the inline position shift and is null-safe.
- The public API gains only `sync()`; every consumer compiles unchanged.

**Exact by construction**: drafts only propose - the target's verify keeps every token the model's own (greedy:
the target's argmax; sampling: kept with the target's probability, else drawn without it - the engines' own
verify, unchanged). The 8-gram table changes *what is proposed*, never *what is answered*.

Not taken (outside the plan's item): basalt's later spec changes - `WAYS` 4 -> 8, `propose_after`, the
`kFirstCap`/`used_[2]` grow rewrite (ec09211c, 56473ab5 and the HEAD state), and basalt's serve-side wiring of
`sync()` into its qwen4exp slot code (f790236b's other hunks). The engines' `reset()` + `append()` call sites are
left as they are and can adopt `sync()` later (see open questions).

## Files

- include/maya/spec/suffix_drafter.hpp - LONG_ORDER, sync(), the second table, dirty_, the private rework, the
  index comment rewritten for both tables and the dirty reset.
- src/spec/suffix_drafter.cpp - the port (above).
- src/spec/suffix_drafter_test.cpp - basalt's four new unit blocks ported verbatim in behaviour: an old source
  behind a common trigram (97bf1f16), the reset forgetting the whole history (d7558e4e), sync's incremental /
  identical / divergent / shrink / empty cases (f790236b), the ctor clamp (f790236b); the growing-table test's
  comment updated to both tables. The --simulate mode is unchanged.
- NOTICE.md - the basalt paragraph (MIT, Copyright (c) 2026 Jesús Gulfo, the three commits) beside the Strata one.

## Tests run and their results

The plan names one test module - the drafter's unit test, `suffix_drafter_test` (CMakeLists.txt:2049-2051). Run
once, CPU-only, at nice -n 19:

- Direct build for a first pass: `g++ -std=c++20 -O2 -Wall -Wextra -Iinclude src/spec/suffix_drafter.cpp
  src/spec/suffix_drafter_test.cpp` - clean (no warnings), `./suffix_drafter_test` -> "suffix_drafter unit tests:
  OK", exit 0.
- The project's own build, into a NEW dir: `cmake -S . -B scratch/build-bs1p5-cmake -DMAYA_BUILD_TESTS=ON
  -DMAYA_NATIVE_EXPERTS=OFF -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF -DCMAKE_BUILD_TYPE=Release` (configure
  exit 0, 2.8 s) then `cmake --build ... --target suffix_drafter_test` (exit 0) then
  `ctest -R "^suffix_drafter_test$" --output-on-failure` -> **1/1 Test #58: suffix_drafter_test ... Passed
  0.09 sec**, 100% tests passed.

No other test module was run (the plan names none; the change is confined to maya_spec, whose only other
consumers are the engines' GPU code - see the manager's list).

## The acceptance the card A/B should change (the plan's note)

The port changes what the drafter *proposes* (longer matches from older sources), so any card A/B whose pass
criterion was "the drafter's proposals / acceptance unchanged" must change it - the proposals changing is the
point. What the A/B should now accept on:

1. **Answer identity across the arms** (the exactness guarantee, now load-bearing): the same prompts at
   temperature 0 give the same tokens with the port as without - drafts only propose, the verify keeps the
   model's own. This is the arm that must not move.
2. **Tokens per window / draft acceptance on quoting-heavy work** at long contexts should rise or hold, not fall:
   file edits, quoted text, a list that comes back (basalt's row: +19% / +17% tokens per window at 33K on a 5090).
   Contexts of 1-3K tokens: within noise - do not fail the arm on a short-context flat row.
3. **The offline gate first**: `suffix_drafter_test --simulate [--k K] FILE.ids ...` replays text as if a model
   had produced it and prints tokens/step, proposals and acceptance per file - no GPU, no model. Run it on the
   box's own corpora (code / chat / an edit transcript) before and after; it should move the same way the card row
   does. (The engines also expose the lookup's own counters - ds4's `SAGUARO_DS4_ROUND_LOG`, mm3/ik2's lookup
   windows/offered/accepted - for the on-card read.)

The dirty reset and `sync()` change costs, not proposals; they need no acceptance row of their own (a request's
reindex just gets cheaper).

## GPU tests left to the manager (none run here)

- The card A/B above on the drafting engines that carry this drafter: ik2's CUDA prompt lookup (and the Metal
  engine's, src/ik2/metal - it compiles src/spec/suffix_drafter.cpp directly), mm3's solo path, ds4's lookup
  beside DSpark. Arms: the ported build vs the base build, the three acceptance rows above.
- A card smoke of each engine after the rebuild (the header changed; no API break, but the engines recompile
  against it - ik2_main.cu, mm3_main.cpp, ds4_main.cpp, the Metal spec header).
- `suffix_drafter_test --simulate` on the box's corpora (CPU-only, but the manager's call where and on what text).
- The Mac/Metal build of src/ik2/metal (not this box's platform).

## Open questions

1. **REPORT-bs1.md was not readable.** The plan says to read
   /data/llm/logs/opencode-dev/plans/q1/bs1-basalt-intake/REPORT-bs1.md (the table row + the ranked list item);
   that path is outside this worktree, and this run's rules forbid reading outside it (no copy exists in the
   worktree or its git history - searched all refs). The acceptance note above is derived from the plan's own line
   and basalt's commit messages; if the report's row carries a different acceptance wording, reconcile it.
2. **Wiring `sync()` into the engines.** The reset()+append() sites that would adopt it (basalt's f790236b wired
   exactly this pattern): src/ds4/ds4_main.cpp:431-432 (Lookup::start), src/mm3/mm3_main.cpp:1219-1220 (the
   per-request reindex), src/ik2/ik2_main.cu:15927-15928 (the request start). Engine code, GPU-side, not named by
   the plan - left for a follow-up the manager can card-test (it skips re-indexing a continued conversation; the
   index contents are identical either way).
3. **engines/qfn's own copy** (engines/qfn/src/spec/suffix_drafter.cpp, strata namespace - it already carries
   `propose_after`) was left alone: the plan names src/spec/suffix_drafter.cpp. If QFN's prompt lookup should get
   the same 8-gram index, that is a separate intake.
4. **Memory note for the card rows**: the two tables at the ceiling are under 256 bytes per token of capacity
   (the header says so); at the default cap (1<<19 tokens) that is ~67 MB worst case, and an idle/short context
   still costs only the 4 MB start. The ds4 elastic path sizes the drafter by --max-context + 4096 - the ceiling
   is unchanged by this port, but the constant-factor doubling of the index is worth a glance in the VRAM/RAM rows.

## Deviations

- The plan's "clone read-only into scratch" was done: scratch/basalt (untracked; scratch/ is gitignored), at
  upstream HEAD c12e85b59; the three commits were read from it (97bf1f16, d7558e4e, f790236b - diffs kept under
  scratch/).
- Commits: one per step - 6eeda7418 (the port + tests), a740f0321 (NOTICE.md), this report (force-added past the
  shared info/exclude that names REPORT-*.md, the house way). Attribution sits in the commit bodies and NOTICE.md
  as the plan directs; no Co-Authored-By / Assisted-by trailers anywhere.