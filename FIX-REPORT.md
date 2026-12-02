# LF1 FIX-REPORT - the card rerun's FIX-FIRST (REVIEW-RESULT.md, 12-02 03:35) fixed

Branch `saguaro/q1-lf1-ling-elastic-drafter`, on top of `2dc4ea824`. Commits: `a6f62b9e0` (fix + trace prints),
`eca6907e3` (CPU test), `db1d88129` (CHANGELOG), this report. No GPU was run anywhere; the manager's card list is §3.

## 0. What the card actually showed (the trace the review asked for, done on paper first)

The rerun's `+452984832` is the tell: `452984832 = 432 MiB = 288 MiB (GPU3 trunk) + 144 MiB (one MLA pair)` —
the exact size the reservation HAD grown to. So the reservation the load path used WAS the grown one (the log's
"0.30 GiB" was just the startup line still printing the trunk's `kv_gib` — both of the review's hypotheses were
true at once). The failing granule was the drafter's FIRST one, and the region it belongs to stood at
`[432 MiB, 576 MiB)`: `kv_reserve_gpu` grew `gp.kv_va` through the drafter's pair, but the MTP block still called
`elastic::mla_pair` a second time with `glast.kv_va` — the GROWN reservation — as the pair's base. The pair moved
exactly one pair outward (288→432 MiB), which is what "the drafter span moved 144 MiB further out" observed.

## 1. Finding -> fix, one by one

**FIX-FIRST "the fix does not hold on the card" — the drafter span is still outside the reservation.**
Fixed in `a6f62b9e0`. The pair is now laid out ONCE: `elastic::reserve_span` (src/ling/ling_elastic.hpp) lays out
the card's WHOLE span — two granule-aligned regions per trunk MLA layer, then the drafter's pair at the trunk
span's end — and returns `regions`, `va` and the drafter's `regions` index, with every region's `[off, off+cap)`
inside `[0, va)` by construction. `Model::kv_reserve_gpu` registers THOSE regions into `gp.kv_reg` itself and
remembers the drafter's index in `Gpu::kv_drafter_reg`. The MTP block computes no offsets and registers nothing —
it picks `mtp_.layer.el_kv = glast.kv_drafter_reg`; there is no second call site that could take the wrong base.
`gp.kv_va` is once again always the reserved size (the destructor's `addr_free` hands back exactly what was
reserved), and the drafter regions join the initial start backing, so the same grow/back/roll-back hooks cover
them from the first token.

**"Trace the exact reservation the failing kv_grow/map call uses on CUDA3 (print its size and the span's
[start,end) at the failure)."** Done, `a6f62b9e0`: the refusal in `kv_back_gpu` now reads
`could not map a context-cache granule at +<off> (region +<start>..+<end>, reservation <bytes> B / <GiB>, this
grow asked to <target> tokens)` — a third failure of this kind names its own cause. Nothing parses that line
(checked serve/, tests/, tools/).

**"Make the size cover trunk + drafter for EVERY card (CUDA3 is the last layer-split stage, where the drafter
lives)."** The card choice is single-sourced: one `mtp_gi` (tensor-parallel first GPU, else the last — on the
smoke, CUDA3) both sizes the reservation (`with_drafter = mtp_here && gi == mtp_gi`) and picks the MTP block's
GPU (`glast = gpus_[mtp_gi]`, `mtp_.layer.dev_idx = mtp_gi`) — previously two spellings of the same rule had to
agree by luck. Every card's reservation covers trunk + the drafter for whichever card hosts it; if the MTP block
ever lands on a card whose reservation was not grown, it now throws a named error ("hosts the MTP block but was
not given a drafter-sized elastic reservation") instead of a cryptic map refusal. Cards that host no drafter stay
trunk-sized on purpose (the extra 144 MiB would be address space wasted on three of four T4s).

**"Add a CPU test that reproduces this card's numbers (131072 ctx, f16, 4-way split, the drafter on the last
stage)."** Done, `eca6907e3`. `test_elastic_kv_reservation_covers_drafter` now drives `elastic::reserve_span` —
the ONE function `kv_reserve_gpu` runs, regions and all — with the smoke's exact numbers: the 4-way split
(12/10/10/10, the 7 MLA layers landing 2,1,2,2 per GPU, drafter on the last stage), 131072 ctx, fp16 rows
1024 + 128 B, 2 MiB granules. It checks every granule of every region of every card against the map invariant
`off + gran <= va`; pins CUDA3's trunk end at the smoke's `+301989888`, the reservation at exactly `452984832`,
and the last drafter granule ending exactly there; and pins failure #2 itself — `mla_pair` run again off the
GROWN va begins at `+452984832` and reaches 576 MiB, so the regression is written down next to its cure. Ran the
verbatim tests.yml line (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4
tests/ling_unit_test.cpp`): **ALL ling_unit_test PASSED**.

**"Without drafting (--drafting off) the same load works and answers."** Untouched path: `--drafting off` / no MTP
tensors -> `mtp_here` false -> no drafter regions, trunk-only reservation, exactly rerun 4's flow.

**"The log prints the pre-fix figure"** (and the previous report's open question, same subject): the elastic
startup line now prints the REAL reservation (`gp.kv_va`), with `", the drafter's cache included"` on the hosting
card — on CUDA3 with drafting it reads `0.42 GiB at 131072 ctx, the drafter's cache included` instead of the
misleading `0.30 GiB`.

**"1.2.6 ships Ling with drafting off by default; this fix goes to 1.2.7."** Noted as the manager's release
call — no default was flipped here (this worktree's engine still honors `--drafting auto` from the setup's own
config, which is what the smoke uses to exercise the fix). The CHANGELOG item (`db1d88129`) was corrected — it
said "the same granule-rounded arithmetic on both sides", which is precisely the pattern the card punished — and
now describes the one-place layout with the rerun's `+452984832` as the second lesson. It stays in the 1.2.6
unreleased-draft section beside the elastic-K/V feature item it belongs to; re-home both together if the manager
cuts them to 1.2.7.

## 2. What was run here (all CPU, one at a time; no GPU, nothing outside the worktree)

- tests.yml's verbatim `ling_unit_test` compile + run: ALL PASSED (the 1.2.6 CI line, no new line added).
- `ninja -C scratch/build-lf1 saguaro-ling` (CUDA sm_75, the 12-02 branch config): 3/3, linked, **never run**,
  no warning in the touched files. `hipcc` is not on this PC, so the src/ling HIP compile stays a card item.
- `serve/qfn_engine.py` untouched (untouched file, untouched generator).

## 3. The manager's GPU list (cards only — none runnable here)

1. The setup's own smoke rerun: 4x T4, Ling-3.2-air Maya-S IQ2_XXS, `--max-context 131072 --kv fp16 --gpus
   0,1,2,3 --drafting auto` — expect CUDA3's line `0.42 GiB ... , the drafter's cache included`, a clean load, and
   an answer; the old `could not map a context-cache granule` message would now also name region and reservation.
2. A long conversation with drafting on: the drafter's rows growing past the start span (the grow hooks now
   include its regions) and the pool giving way.
3. `--drafting off` regression: unchanged load (rerun 4's behavior), trunk-only `0.30 GiB` line without the suffix.
4. Elastic off (`SAGUARO_LING_ELASTIC_KV=0`) with drafting on: static caches, untouched path.
5. Elastic restore with the drafter loaded (disk restore points, the smoke's `ling restore` line).
6. `--tp auto` on 2+ GPUs: the drafter's pair must land inside GPU0's reservation (mtp_gi = first card under tp).
7. src/ling HIP compile (`hip_syntax_check` / ROCm host) — not available on this PC.

## 4. Open questions for the manager

- The `CUDA%d VRAM before the expert pool ... state/KV (N ctx) %.2f GiB` line still prints the trunk's state/KV
  bytes on purpose — that exact format is parsed by `serve/server.py` (`_context_cost`) and
  `serve/test_load_progress.py`; only the elastic line changed. If the dashboard should show the grown
  reservation too, that is a serve-side change for another card.
- The drafter's start span is now backed BEFORE the expert pool is planned (the pool budget sees it as in use,
  like the trunk's own start span); the 1.25 GiB headroom comment ("includes optional MTP dense+KV ~0.35 GiB")
  was left as is — a card can say whether the last stage's pool shrank noticeably with drafting on.
- Draft-token rows past the trunk's last position (`--spec-k`) ride the same `kv_conv_advance` backing as the
  trunk's rows — real behavior only a card can show (list item 2).
