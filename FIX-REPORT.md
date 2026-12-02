# LF1 FIX-REPORT - the card round's FIX-FIRST (REVIEW-RESULT.md) fixed

Branch `saguaro/q1-lf1-ling-elastic-drafter`, on top of the manager's card result `2dc4ea824` (with review
round 2 `48ab039e3` in between - REVIEW-RESULT.md as committed there carries both the local F1-F3 review and the
manager's card result verbatim, and every finding of BOTH is answered below). Commits: `a6f62b9e0` (fix + trace
prints), `eca6907e3` (CPU test), `db1d88129` (CHANGELOG wording), this report `4984e2016` (now updated),
`bfbdf7a71` (CHANGELOG item moved to 1.2.7), `b1c91fa17` (align_up nit). No GPU was run anywhere; the manager's
card list is §3.

## 0. What the card actually showed (the trace the card asked for - review round 2 §1 agrees)

The rerun's `+452984832` is the tell: `452984832 = 432 MiB = 288 MiB (GPU3 trunk) + 144 MiB (one MLA pair)` -
the exact size the reservation HAD grown to. So both of the card's hypotheses were true at once: the reservation
the load path used WAS the grown one (the review round 2 replay: the with_drafter extension ran on CUDA3, the
MTP placement began from the grown `glast.kv_va`), AND the log printed the trunk's `kv_gib`, never the reserved
size. The real bug (F1's wording): the placement - `kv_reserve_gpu` set `gp.kv_va` to the grown size, and the
MTP block then ran `elastic::mla_pair` a SECOND time with `glast.kv_va` as the pair's base, so the drafter's
regions landed at `[432 MiB, 576 MiB)` against a `[0, 432 MiB)` reservation and the first backing granule fell
exactly on the reservation's end.

## 1. Finding -> fix, one by one

**F1 BLOCKER (and the card's "the fix does not hold on the card") - drafter pair outside the reservation.**
Fixed in `a6f62b9e0`. Round 2's fix direction (grow the reservation but keep `kv_va` at the trunk end so the MTP
block re-derives the right offsets, with a separate reserved-size field for the destructor) was followed in
spirit and beaten in strength: the MTP block re-derives NOTHING now. `elastic::reserve_span`
(src/ling/ling_elastic.hpp) lays out the card's WHOLE span once - two granule-aligned regions per trunk MLA
layer, then the drafter's pair at the trunk span's end - and returns `regions`, `va` and the drafter's region
index, with every region's `[off, off+cap)` inside `[0, va)` by construction. `Model::kv_reserve_gpu` registers
THOSE regions into `gp.kv_reg` itself (remembering the drafter's index in `Gpu::kv_drafter_reg`), so there is no
second call site with a base to get wrong, and the drafter regions join the initial start backing (the same
grow/back/roll-back hooks cover them from the first token).

**F2 HIGH - `kv_va` (576 MiB) overshoots the reservation (432 MiB), so `addr_free` frees more than was reserved;
the previous report's "side benefit" claim false as committed.** Correct, and it dies with F1 in the same commit:
the MTP block no longer assigns `glast.kv_va` at all, `kv_va` is set exactly once - to the reserved size - and
the destructor's `vmm::addr_free` again hands back precisely what `vmm::reserve` took. (The old fix's message
claimed this; it was indeed false as committed. It is now true by construction.)

**"Make the size cover trunk + drafter for EVERY card (CUDA3 is the last layer-split stage, where the drafter
lives)."** Round 2 §1 argues - correctly - that growing EVERY card would not fix the placement and is not
needed (the drafter registers on exactly one card), and the fix agrees: only the hosting card grows. What the
card asked for is honored as: for WHICHEVER card hosts the drafter - last layer-split stage, or GPU0 under tp -
the reservation covers trunk + drafter, and the two card choices are now ONE value (`mtp_gi` sizes the
reservation `with_drafter` AND picks `glast`/`mtp_.layer.dev_idx`), with a named throw ("hosts the MTP block but
was not given a drafter-sized elastic reservation") if they ever diverge, where before it silently mapped outside
and died at the driver.

**F3 HIGH + the card's "add a CPU test that reproduces this card's numbers (131072 ctx, f16, 4-way split, the
drafter on the last stage)"** - the old test modeled the MTP side from `trunk_va` while the engine passed the
grown `kv_va`, so it passed on the broken tree. Fixed in `eca6907e3`: the test now drives `elastic::reserve_span`
- the ONE function `kv_reserve_gpu` runs, regions and all, so the test and the engine cannot disagree about the
composition - with the smoke's numbers (the 4-way split 12/10/10/10 putting the 7 MLA layers 2,1,2,2 per GPU,
drafter on the last stage, 2 MiB granules). It checks every granule of every region of every card against
`off + gran <= va` (the map invariant, granule by granule - the review's `drafter_end <= reserved` ask included),
pins CUDA3's trunk end at the original smoke's failure offset `+301989888`, the reservation at exactly `452984832`, and
`kv_va == reserved` is structural (`gp.kv_va = sp.va`, set once). And the broken composition is pinned as a
construction too: `mla_pair` run a second time off the GROWN va begins at `+452984832` and reaches 576 MiB -
round 2's repro (`scratch/repro_lf1_composition.cpp`) and this test now assert the same fact, the test from
inside the real reservation function. The verbatim tests.yml line PASSES on the FIXED tree (`ALL ling_unit_test
PASSED`) - round 2's complaint was that it passed on the broken one; the difference is that the test now runs
the engine's own composed function, not a hand-fed pair placement.

**"Trace ... (print its size and the span's [start,end) at the failure)."** Done in `a6f62b9e0`: the refusal in
`kv_back_gpu` now reads `could not map a context-cache granule at +<off> (region +<start>..+<end>, reservation
<bytes> B / <GiB>, this grow asked to <target> tokens)` - a third failure names its own cause. Nothing parses
that line (checked serve/, tests/, tools/).

**OQ1 / round-2 nit :100 - the startup line prints `kv_gib`, not the reservation ("switching it to the reserved
size would have shown 0.42 GiB here").** Done in `a6f62b9e0`: the elastic line prints `gp.kv_va` and appends
", the drafter's cache included" on the hosting card - CUDA3 now reads `0.42 GiB at 131072 ctx, the drafter's
cache included`. The separate `CUDA%d VRAM before the expert pool ... state/KV ...` line keeps printing the
trunk's bytes: that exact format is parsed by `serve/server.py` (`_context_cost`) and
`serve/test_load_progress.py` - left alone on purpose (§4).

**Round-2 nit :102 - `ling::elastic::align_up` duplicates the file-local one.** Done in `b1c91fa17`: the
file-local one now delegates - one arithmetic in the tree, the six old call sites untouched.

**Round-2 nit :104 / OQ4 - the "could not not back" typo.** grep: it is in commit `d8ffbad26`'s MESSAGE only,
never in the code (the runtime string is "could not back the drafter's context-cache start span", which this
round's replacement keeps). Nothing to change in the tree.

**Round-2 §3 :82 - "the CHANGELOG item's release section must move with [the fix to] 1.2.7 (or its promise be
dropped for 1.2.6)".** Done in `bfbdf7a71`: a new `### Saguaro 1.2.7 (unreleased - draft)` section now carries
the item, whose parenthetical reads "1.2.6 ships Ling with drafting off by default; the drafter returns with
this fix". (The item rode with it the ERNIE-link indent nit - the third space commit `0ec7f15f0` once removed
- and is corrected again in the same commit.)

**"Without drafting (--drafting off) the same load works and answers."** Untouched path: no MTP tensors or
`--drafting off` -> `mtp_here` false -> no drafter regions, trunk-only reservation, rerun-4's flow.

## 2. What was run here (all CPU, one at a time; no GPU, nothing outside the worktree)

- tests.yml's verbatim `ling_unit_test` compile + run (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror
  -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp`): **ALL ling_unit_test PASSED** (twice - on the tree
  with the fix and the new test, and again after the final nit commit).
- `ninja -C scratch/build-lf1 saguaro-ling` (CUDA sm_75, the branch's 12-02 configure): clean, 0 warnings in the
  touched files, **never run**. `hipcc` is not on this PC, so the src/ling HIP compile stays a card item.
- `serve/qfn_engine.py` and `engines/qfn/serve/server.py` untouched.

## 3. The manager's GPU list (cards only - none runnable here; round-2 §4 with the same content)

1. The setup's own smoke rerun: 4x T4, Ling-3.2-air Maya-S IQ2_XXS, `--max-context 131072 --kv fp16 --gpus
   0,1,2,3 --drafting auto` - expect CUDA3's elastic line to read `0.42 GiB ... , the drafter's cache included`,
   a clean load, and an answer; any future map refusal now prints its region span and reservation size.
2. Elastic + drafter growth past the start span on the drafter's card, pool give-way under pressure,
   draft-accept correctness (and the `--spec-k` rows riding the same `kv_conv_advance` backing).
3. Elastic + drafter with `--tp` - the drafter's pair then joins GPU0's reservation (`mtp_gi` = first card).
4. `SAGUARO_LING_ELASTIC_KV=0` start with `--drafting auto` (static caches, untouched path).
5. Elastic restore / roll-back over the drafter's regions.
6. HIP compile of src/ling incl. ling_elastic.hpp (`hip_syntax_check` / ROCm host).
7. `--drafting off` regression (rerun 4's behavior; trunk-only line without the drafter suffix).

## 4. Open questions for the manager

- The `CUDA%d VRAM before the expert pool ... state/KV (N ctx) %.2f GiB` line still prints the trunk's state/KV
  bytes on purpose (parsed by `serve/server.py` `_context_cost` + `serve/test_load_progress.py`); only the
  elastic line shows the grown reservation now. If the dashboard should scale the GROWN reservation, that is a
  serve-side change for another card.
- The drafter's start span is now backed BEFORE the expert pool is planned (the pool budget sees it as in use,
  like the trunk's own start span; the old code backed it after the pool took its slots). The 1.25 GiB headroom
  comment ("includes optional MTP dense+KV ~0.35 GiB") is unchanged - a card can say whether the last stage's
  pool shrinks noticeably with drafting on.
- The elastic line's new suffix changes that line's text (nothing parses it - checked); if any runbook greps the
  old form verbatim, it needs the suffix.
