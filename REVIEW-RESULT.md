# LF1 review round 3 (local agent) - read-only; REVIEW-RESULT.md only. Diff 59262d554..HEAD (tip 016083e72).

MERGE-WITH-NITS - the card round's FIX-FIRST is fixed structurally (one layout, run once, registered where it
is reserved); no correctness bug found on CPU. The manager's 4x T4 smoke rerun stays the ship gate (item G1).

## 1. The fix, verified at HEAD

- ONE layout: `elastic::reserve_span` (src/ling/ling_elastic.hpp:51-71) places 2 regions per trunk MLA layer
  and, on the hosting card, the drafter's pair at the trunk span's end; every region's `[off, off+cap)` ends
  at `s.va` by construction (`mla_pair`, src/ling/ling_elastic.hpp:27-38: `va_end = out[1].off + out[1].cap`).
- ONE registrant: `Model::kv_reserve_gpu` (src/ling/ling_model.cu:332-368) registers exactly those regions -
  trunk layers in `gp.l0..l1` order (355-360), the drafter's pair at `Gpu::kv_drafter_reg` (361-362, field
  src/ling/ling_model.hpp:349) - then reserves `sp.va` (363) and sets `gp.kv_va = sp.va` (366), ONCE.
- The old failure mode is unreachable: the MTP block (src/ling/ling_model.cu:1749-1760) computes no offsets
  and registers nothing - it picks `el_kv = glast.kv_drafter_reg` (1759) and throws a named error (1755-1757)
  if reservation card and MTP card ever disagree. The round-1/rerun constructions (pair re-derived off the
  grown `kv_va`) have no call site left.
- Arithmetic equality with base for non-drafter cards: old `r1.cap = o2 - o1` with `o2 = align_up(o1 +
  align_up(ctx*lat, gran))` == `align_up(ctx*lat, gran)` == `mla_pair`'s `out[0].cap`; same layer order,
  same region indices. F2 is dead by construction: `addr_free(gp.kv_base, gp.kv_va)`
  (src/ling/ling_model.cu:2415) hands back precisely what `vmm::reserve` took.

## 2. Findings (none blocking)

- **N1 LOW (behaviour note, intentional):** the elastic startup line now prints `gp.kv_va`, not the trunk's
  `kv_gib` (src/ling/ling_model.cu:1697-1702) - on EVERY card the number changes meaning (CUDA3's trunk
  0.30 GiB of state/KV bytes vs the 0.28 GiB actually reserved; hosts show 0.42 GiB + suffix). This is
  round 2's nit :100, it prints what the line claims (the reserved address space), and nothing parses it:
  `git grep "reserved as address space"` finds only the print site; the parsed line is the untouched
  `CUDA%d VRAM before the expert pool ... state/KV (%d ctx) %.2f GiB` (src/ling/ling_model.cu:1632-1635,
  `kv_gib` still used there - no unused-variable) consumed by serve/server.py:1818. Runbooks greping the old
  numbers/suffix need the new form (FIX-REPORT §4.3 says so).
- **N2 LOW (error-text drift at the exact failure the manager greps):** the drafter's start backing moved
  into the per-card start loop (src/ling/ling_model.cu:1323-1331) and runs BEFORE the pool plan; under
  pressure it now halves `t0` like the trunk and finally throws "could not back even 128 positions"
  (1326-1329). The string "could not back the drafter's context-cache start span" now survives only in the
  card-divergence throw (1755-1757), where it can no longer mean "out of memory". Nothing in serve/*.py
  matches either string (grep). Smoke reruns should grep for a clean load, not for the old phrase's absence.
  The pool budget now sees the drafter's few MiB of start backing as in use (like the trunk's own) -
  FIX-REPORT §4.2 hands the "does the last stage's pool shrink?" question to the card, correctly.
- **N3 INFO (residual test gap, accepted):** `kv_reserve_gpu`'s wiring (slot indices, `gp.kv_va = sp.va`,
  the divergence throw) is CUDA-side and not CPU-exercisable; the CPU test pins the composed layout and both
  failure constructions, and the engine-side second-layout arithmetic no longer exists to be gotten wrong,
  so the invariant is structural. Round-2 F3's demand (a test on this card's numbers driving the engine's
  own composition function) is met; the remainder is what the T4 rerun (G1) covers.
- Round 2's list is otherwise closed: :100 = N1 above (done); :102 align_up dedup (src/ling/ling_model.cu:318
  delegates to src/ling/ling_elastic.hpp:14, identical arithmetic, six call sites unchanged); :104 typo is in
  `git log` d8ffbad26's message only - `git grep -i "could not not"` hits docs only; :82 the CHANGELOG item
  now sits in the new `### Saguaro 1.2.7 (unreleased - draft)` section with the card's shipping sentence
  ("1.2.6 ships Ling with drafting off by default; the drafter returns with this fix").

## 3. Checked clean (file:line)

- **Predicate/card coherence:** `mtp_here` (src/ling/ling_model.cu:1312) == the MTP guard (1721): `mtp_want`
  is inserted at 1001-1008, filled 1018-1021, and any missing tensor throws at 1028-1031 - before 1312 - and
  the map is never mutated after; `elastic_kv_` assigned once (1220). `mtp_gi` (1313) sizes the reservation
  (1322), picks `glast` (1722) and `mtp_.layer.dev_idx` (1747); old `(tp&&ngpu>1)?0:ngpu-1` / `gpus_.back()`
  == `gpus_[mtp_gi]` since `gpus_.size() == ngpu` (1034). One card choice, named throw on divergence.
- **Feature OFF:** `kv_reserve_gpu` runs only under `if (elastic_kv_)` (1314); the MTP elastic branch is
  `if (elastic_kv_)` (1749); the static else-branch (1703-1708) and all static prints are untouched; with
  drafting off / `mtp_want` empty, `with_drafter` is false on every card -> base's exact regions. N1/N2 are
  the only elastic-on deltas, both intended.
- **Locks/threads/stdout:** no lock in the diff; reserve/register/back loop runs on the main thread before
  the loader threads spawn (1334-1339) - `l.el_kv`/`kv_drafter_reg` are written-before-read; both new
  `fprintf`s are the same single-threaded stderr sites as before. Pool is a separate reservation
  (`vmm::reserve(&gp.pool_base, ...)`, 1680-1684), so kv_va growth cannot shadow pool VAs.
- **Lifecycle:** drafter regions join `kv_reg`, so the grow (`kv_back_gpu` 387-392), roll-back
  (`kv_unback_gpu` 452-464), restore backing (6298+) and the destructor's unback/`addr_free` (2415) cover
  them with no extra code - and the refusal trace now names the region span, reservation bytes/GiB and grow
  target (409-415), the card's trace ask.
- **Generated file:** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` not in the diff - no extract
  needed. **Hygiene:** no outside paths or secrets in the src/tests diff (grep `/data|/tmp|/opt|secret`); no
  Co-Authored-By / Claude-Session / Assisted-by trailers in any commit of the range; HIP-safe plain C++ in
  the new header (no CUDA constructs).

## 4. Runs here (CPU only, one module at a time; nothing run on a GPU; nothing outside the worktree)

- tests.yml:66-67 verbatim (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4
  tests/ling_unit_test.cpp`): **ALL ling_unit_test PASSED**, rc=0, incl.
  `test_elastic_kv_reservation_covers_drafter` (tests/ling_unit_test.cpp:980-1049, wired into main). It
  drives the engine's own `reserve_span` with the card's numbers (131072 ctx, f16 rows 1024+128 B, 2 MiB
  granules, MLA split 2/1/2/2, drafter on the last stage): granule-multiple gap-free spans, every granule
  `off + gran <= va` on every card, CUDA3's trunk end pinned at +301989888, reservation at exactly
  452984832, the last drafter granule ending there, and failure #2 pinned as a construction (`mla_pair` a
  second time off the grown va starts at 452984832 and reaches 576 MiB). (scratch/ling_unit_test_r3{,.out})
- **saguaro-ling (CUDA sm_75): compiled at this source, never run.** `ninja -C scratch/build-lf1
  saguaro-ling` rc=0 ("no work to do", 0 warnings in scratch/ninja-saguaro-ling-r3.log) - and the existing
  `ling_model.cu.o` + linked `saguaro-ling` (scratch/build-lf1, 04:28:02) are NEWER than every source file
  (tip: ling_model.cu 04:26:17, ling_elastic.hpp 04:05:36), i.e. the artifacts were built from this exact
  tip source; `b1c91fa17` (the last source commit) only rewrote the `align_up` one-liner. No ROCm here, so
  the HIP compile stays a card item.

## 5. GPU tests - manager only (none run here; FIX-REPORT §3 list stands)

1. The setup's smoke rerun (4x T4, Ling-3.2-air Maya-S IQ2_XXS, 131072 ctx, f16, gpus 0,1,2,3, drafting
   auto): expect CUDA3 "0.42 GiB ... , the drafter's cache included", clean load, an answer; any refusal now
   prints its region span + reservation size.
2. Growth past the start span on the drafter's card + pool give-way + draft-accept correctness.
3. `--tp` (drafter pair then joins GPU0's reservation, `mtp_gi = 0`).
4. `SAGUARO_LING_ELASTIC_KV=0` with `--drafting auto` (untouched static path - regression look).
5. Elastic restore/roll-back over the drafter's regions.
6. HIP compile of src/ling incl. ling_elastic.hpp (gfx1100/gfx1201).
7. `--drafting off` regression (trunk-only line, no suffix; note N1's number change vs the old binary).

## 6. Method

Read-only review at tip 016083e72; only this file written (scratch/: ling_unit_test_r3 + .out,
ninja-saguaro-ling-r3.log, all CPU). Base 59262d554..HEAD full diff read (src/ling/ling_elastic.hpp new,
ling_model.cu/.hpp, tests/ling_unit_test.cpp, CHANGELOG, docs/CARD log). No GPU touched (no CUDA/HIP test
binary, no engine, no nvidia-smi), no path outside the worktree.
