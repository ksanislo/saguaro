# LF1 review round 2 (local agent) - read-only; REVIEW-RESULT.md only. Verdict after the manager's card round.

FIX-FIRST - the card round (CARD-engine-20261202-0335.log, committed at 2dc4ea824) confirms the round-1
finding 1 exactly: the drafter's pair still stands one pair OUTSIDE the reservation. My round-1 CPU repro
predicted the card's new failure offset (+452984832) before the card ran it.

## 1. Trace of the manager's card failure - answering its two hypotheses

The card log's fixed-binary run (CARD-engine-20261202-0335.log:108-128, 03:35:38):
  ling elastic: CUDA3 state/KV reserved as address space (0.30 GiB at 131072 ctx) ...   (:120)
  ling elastic: CUDA3 could not map a context-cache granule at +452984832               (:127)
  saguaro ling: saguaro ling: could not back the drafter's context-cache start span      (:128)

The failing call is `vmm::back(gp.kv_base, rg.off + need[i].off, ...)` in `kv_back_gpu`
(src/ling/ling_model.cu:407-409), reached from the MTP block's start backing
(src/ling/ling_model.cu:1762-1763). Neither hypothesis in the card result is quite right:

- "The reservation size you changed is not the one this load path uses" - disproved. The failing offset
  MOVED from +301989888 (old binary, log:35/:59) to +452984832 (new binary, log:127). 452984832 = 432 MiB
  = trunk (288 MiB) + one drafter pair (144 MiB). The drafter's regions begin at `align_up(glast.kv_va)`
  (src/ling/ling_model.cu:1744), so at :1744 `glast.kv_va` was 432 MiB - the with_drafter extension
  (src/ling/ling_model.cu:357-363) DID run on CUDA3 in this load (non-tp, so mtp_gi = ngpu-1 = 3,
  src/ling/ling_model.cu:1311, and glast = gpus_.back(), :1713). The reservation made at
  src/ling/ling_model.cu:364 was trunk+pair = 432 MiB, and it is exactly the reservation this call maps
  against - the drafter's first granule simply starts at its end.
- "The log prints the pre-fix figure" - right, but by design and unchanged on both binaries: the line
  prints `kv_gib`, the TRUNK's bytes (src/ling/ling_model.cu:1690-1693), which was never the reserved size
  (the 0.28 GiB VA printed 0.30 GiB even pre-fix; CUDA1's 0.16 GiB is its MLA-poor trunk). This is the
  coder report's OQ1, deliberately left alone; the grown 0.42 GiB reservation cannot show up in that line.

The actual bug is the placement, not the coverage: `kv_reserve_gpu` assigns the GROWN `va` to `gp.kv_va`
(src/ling/ling_model.cu:367), and the MTP block then starts `mla_pair` FROM that grown value
(:1744), so the pair lands at [432, 576) MiB against a [0, 432) MiB reservation - the same relationship
that killed the original smoke at [288, 432) against [0, 288). Sizing EVERY card's reservation for
trunk+drafter (the card result's prescription) would NOT fix this: the failing card already has the grown
reservation; its placement would still start at the grown `kv_va` and fail at the same +452984832. And it
is not needed: the drafter's regions are registered on exactly ONE card (`glast`, :1713, mirroring
:1310-1311) - the other three never map the drafter's span.

## 2. Findings (round 1, now card-confirmed)

### F1 BLOCKER - drafter pair still outside the reservation (src/ling/ling_model.cu:367 + :1744)
`kv_reserve_gpu` extends `va` through the drafter's pair then sets `gp.kv_va = va` (:367); the MTP block
re-derives its pair from `glast.kv_va` (:1744), placing it after the reserved drafter span. CPU replay of
the two committed call-site sequences through the real src/ling/ling_elastic.hpp with the smoke's GPU3
numbers (scratch/repro_lf1_composition.cpp): trunk 288 MiB, reserved 432 MiB, drafter span [432, 576) MiB,
first granule +452984832, "inside reservation: NO", rc=1 - the card log :127 is byte-for-byte this number.
Fix direction (coder round): reserve trunk+pair but keep `gp.kv_va` at the TRUNK end until the MTP block
registers the pair - e.g. record the reserved size in its own field (used by the destructor's
`vmm::addr_free`, src/ling/ling_model.cu:2419, instead of `kv_va`) - so :1744 re-derives the offsets the
reservation opened and its `va_end` == the reserved size.

### F2 HIGH - kv_va overshoots the reservation; the report's "side benefit" is false as committed
`glast.kv_va = va_end` (:1759) becomes trunk + 2 pairs (576 MiB) on a 432 MiB reservation, so
`vmm::addr_free(gp.kv_base, gp.kv_va)` (:2419) frees more than was reserved - the exact condition
d8ffbad26 claims fixed ("gp.kv_va now always equals the reserved size", REPORT §2). Falls out of F1.

### F3 HIGH - the new test pins the intent but not the composition that broke
`test_elastic_kv_reservation_covers_drafter` models the MTP side as `mla_pair(trunk_va, ...)`
(tests/ling_unit_test.cpp:1003-1004) - the trunk end - while the engine passes the grown `glast.kv_va`
(:1744). The verbatim tests.yml:66 line passes on the broken tree (ALL ling_unit_test PASSED, rc=0,
scratch/ling_unit_test.out) while the real-sequence replay fails (rc=1). The card round asked for a CPU
test on this card's numbers (131072 ctx, f16, 4-way split, drafter on the last stage):
scratch/repro_lf1_composition.cpp already drives exactly those numbers and reproduces the card's failure
offset - it should become the fix round's test, extended to chain reserve(with_drafter=true) -> MTP
placement and assert `drafter_end <= reserved` and `kv_va == reserved`.

## 3. Checked clean (unchanged from round 1, re-verified at HEAD)

- Feature OFF: `kv_reserve_gpu` only runs under `if (elastic_kv_)` (src/ling/ling_model.cu:1302, :1315);
  `mtp_here`/`mtp_gi` are locals of that block; the MTP elastic branch is `if (elastic_kv_)` (:1740).
  Elastic-ON non-drafter cards keep byte-identical trunk offsets (the refactor's arithmetic equals the
  old: `r1.cap = o2 - o1` was already `align_up(ctx*lat, gran)`). The card's --drafting-off run loading
  and answering (manager note, rerun 02:51) fits `mtp_here = false`.
- Card/predicate agreement: `mtp_here` (:1310) equals the MTP guard (:1712); `mtp_want` is filled and
  validated before either site (:994-1025) and never mutated; `mtp_gi` (:1311) picks the same Gpu as
  `glast` (:1713).
- Locks/threads/stdout: no locks, no threads, no new stdout in the diff; the reserve loop is single-threaded
  before the per-GPU loader threads (:1327+). (The log's doubled "saguaro ling: saguaro ling:" prefix is
  pre-existing, in the original smoke too.)
- Generated file: serve/qfn_engine.py not in the diff. No outside paths or secrets in the diff; commit
  trailers clean. CHANGELOG item sits in 1.2.6 (CHANGELOG.md:61) - note: the card round now says the fix
  moves to 1.2.7, so that item's release section must move with it (or its promise be dropped for 1.2.6).
- Runs re-verified here: tests.yml:66-67 verbatim, CPU-only, rc=0 (scratch/ling_unit_test.out). CUDA
  sm_75 build not re-run here (nvcc is outside the worktree); compile success says nothing about F1,
  which is a driver-ordering fact at load.

## 4. GPU tests - left to the manager (none run here)

1. The T4 smoke rerun - only after F1 is fixed; on current HEAD it fails at +452984832 (log:127).
2. Elastic + drafter growth past the start span on the drafter's card, pool give-way under pressure,
   draft-accept correctness (REPORT §5.2).
3. Elastic + drafter with `--tp` - drafter pair then joins GPU0's reservation (REPORT §5.3).
4. `SAGUARO_LING_ELASTIC_KV=0` start with `--drafting auto` (REPORT §5.4).
5. Elastic restore/roll-back over the drafter's regions (REPORT §5.5).
6. HIP compile of src/ling incl. ling_elastic.hpp (REPORT §5.6).

## 5. Nits

- OQ1 stands and the card round re-lived it: the startup line prints `kv_gib`, not the reservation
  (src/ling/ling_model.cu:1690-1693) - switching it to the reserved size would have shown 0.42 GiB here.
- `ling::elastic::align_up` (src/ling/ling_elastic.hpp:13) duplicates the file-local one
  (src/ling/ling_model.cu:318) - harmless, different namespaces.
- OQ4 (d8ffbad26's "could not not back" typo) acknowledged, cosmetic.

## 6. Manager's CARD RESULT (2dc4ea824) - preserved verbatim; its file was this review's slot

# CARD RESULT (manager, mangonel 4x Tesla T4, 12-02 03:35 PST) - FIX-FIRST: the fix does not hold on the card

FIX-FIRST

Built saguaro-ling from this branch (6b54a52db, + dev's add_profile fix dc60f6de7 so the server starts it), ran the
setup's own config (Ling-3.2-air Maya-S IQ2_XXS, --max-context 131072, --kv fp16, --gpus 0,1,2,3, --drafting auto):
  ling elastic: CUDA3 state/KV reserved as address space (0.30 GiB at 131072 ctx) ...   <- unchanged
  ling elastic: CUDA3 could not map a context-cache granule at +452984832                <- was +301989888
  saguaro ling: could not back the drafter's context-cache start span
(full log: CARD-engine-20261202-0335.log). The drafter span moved 144 MiB further out but the reservation the log
reports is the same 0.30 GiB, so either the reservation size you changed is not the one this load path uses, or the
log prints the pre-fix figure. Trace the exact reservation the failing kv_grow/map call uses on CUDA3 (print its
size and the span's [start,end) at the failure), make the size cover trunk + drafter for EVERY card (CUDA3 is the
last layer-split stage, where the drafter lives), and add a CPU test that reproduces this card's numbers
(131072 ctx, f16, 4-way split, the drafter on the last stage). Without drafting (--drafting off) the same load works
and answers (rerun 4, 02:51). 1.2.6 ships Ling with drafting off by default; this fix goes to 1.2.7. No GPU here.

(Section 1 above is the trace that result asked for.)

## 7. Method and file history

Read-only review; only this file was written this round (scratch/: repro_lf1_composition.cpp + binary,
ling_unit_test + .out, all CPU). CPU-only runs: the tests.yml ling line and the repro. No GPU touched, no
path outside the worktree used. History note: the round-1 review was written here but never committed
(reflog shows no review commit between 6b54a52db 03:18 and the manager's 2dc4ea824 03:44); the manager's
card result took the REVIEW-RESULT.md slot, and this file restores the review with the card result
preserved verbatim in section 6.
