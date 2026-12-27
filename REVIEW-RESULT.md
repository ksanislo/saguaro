# REVIEW-RESULT-ling-prompt-slot-143

VERDICT: MERGE-WITH-NITS

Read-only review of `git diff 9980a39d36..HEAD` (4 commits: 729554887b, 0e1e5f6ff7, 4164c21dfa, bae01cde31)
against PLAN-ling-prompt-slot-143.md and REPORT-ling-prompt-slot-143.md. Every load-bearing claim re-verified
first-hand; the verification runs are listed at the end. No FIX-FIRST ground, no BLOCKED.md: every required
step was reachable here and is done. No GPU touched (no card run, no engine, no nvidia-smi).

## The change, checked

The fix (src/ling/ling_slot_restore.hpp, the one pure rule; src/ling/ling_model.cu's three restore sites) is
correct as far as I can prove on CPU:

- **The rule** (src/ling/ling_slot_restore.hpp:37-58): a slot's map entries move only after its `read`
  returns true; a failed read leaves `slot[e] = -1` and `out_owner[sl] = -1` (free, never resident over the
  prompt's/picture's rows), the run continues to every other slot, and the first failure is reported. The
  `e < 0 || e >= slot.size()` skip (ling_slot_restore.hpp:41) matches the released code's guards
  (`e >= 0 && e < c_.n_expert` in encode_image/vreclaim; `pick` in the prefill tail never holds -1 or >= NE -
  ling_model.cu:5647-5663). The owner==out_owner aliasing at the two vision sites (ling_model.cu:6633, 6717 -
  the same vector passed as both) is safe: `owner[sl]` is read before `out_owner[sl]` is written in each
  iteration, and later iterations read later indices.
- **Site 1, the prefill borrowed-tail restore** (ling_model.cu:5666-5705): on the happy path the copies go in
  the same order on the same stream (host_blobs: one async copy per slot; SSD: read, copy, sync per slot) and
  the maps end at the same values - bit-identical where no read fails. A failed read now leaves the slot free
  in both maps, the maps still go up (ling_model.cu:5692-5697), and after all borrowed layers are decided and
  synced the request ends with "ling prefill: layer N expert M read failed at the tail restore - the slot
  stays free; the next request reads the expert again" (ling_model.cu:5701-5705) - the same throw-and-let-the-
  caller-say-it pattern the released code already uses for a failed staging read (ling_model.cu:4542) and the
  CPU lane (ling_model.cu:3193); the serve loop's catches (ling_main.cu:1702, 2439) carry it. The macro
  buffers live inside `gp.vram_pool` (ling_model.cu:5126-5140), so the throw leaks no device allocation.
- **Sites 2-3, encode_image / vreclaim** (ling_model.cu:6622-6661, 6705-6744): a failed layer's freed slots
  are marked in `h_slot` and `owners`, `h_owner` follows the device's owner read, and both maps are uploaded
  before the call returns false (the serve loop prints "ERR %s" for both - ling_main.cu:2129-2138, 2230-2237;
  the chat paths end the request or throw on false - ling_main.cu:2026-2042, 2346-2360, 3005, 3059). The
  happy path uploads nothing, as before - correct, because `fl.slot`/`fl.owner` are separate `dev_alloc`
  buffers (ling_model.cu:2269-2270), not inside the lent pool tail, so the picture's bytes never touch the
  device's maps, and the host `h_slot` is kept in sync with the device by every map-changing path
  (ling_model.cu:4759-4763). `vreclaim` releases the lend even on failure (ling_model.cu:6738-6740) - right:
  the maps say which slots stayed free, and the next request's miss reads them again. encode_image keeps the
  picture's own error first and the read failure beside it (ling_model.cu:6655-6658, bae01cde31).
- **The test** (tests/ling_unit_test.cpp:1410-1497, part 16) runs the production rule over a fake file whose
  read fails once: the failed slot stays free and is reported, nothing is copied for it, the slots after it
  are still decided, the released mark-before-read bookkeeping simulated on the same fake leaves it resident
  (the defect pinned as contrast), the re-read on a healthy fake decides every slot, a -1 owner is skipped,
  and a slot below `from` is untouched. It exercises the rule the three sites now share; the sites' own
  wiring is GPU-internal and goes to the manager's card runs (listed below). Ran it myself: ALL PASS, rc 0.
- **OFF-behaviour / switch**: there is no switch, and the report says why (REPORT:106-108): this is a
  failure-path correctness fix, the success path is bit-identical, and a switch that turned the fix off would
  re-enable silent wrong answers. I accept that reading of RULES' switch rule (it is for changes that alter
  the measured path); noted as N2 below.
- **D-069**: no decision anywhere in the diff reads a card's product name - the elastic gate reads
  `pr.integrated` and VMM availability only (ling_model.cu:1354-1384, pre-existing, untouched).
- **Locks / threads / stdout**: the new code takes no lock, starts no thread, and prints nothing on any path
  (the errors leave through the return values and the throw). The GLM `lock_guard` in `vision_reclaim` is
  pre-existing and untouched.
- **Generated files**: serve/qfn_engine.py is not in the diff. No paths outside the repo, no secrets: the
  report names the out-of-worktree host report once and says it was not read (REPORT:4-5).
- **Step 3's survey** - each engine's place re-checked at its named lines: ds4 `borrow_end_core` unmarks a
  failed read's slot, names its host copy and zeroes every member's device table entry
  (src/ds4/ds4_model.cu:24689-24730); hy4's HY4_LEND takes every lent expert out of the slot maps before the
  prompt carves (src/hy4/hy4_model.cu:8649-8659); ik2's `lend()` drops each lent slot from the index at lend
  time (src/ik2/ik2_main.cu:1984-1998); mm3's `drop_slots` drops, never restores (src/mm3/mm3_model.cu:3740-
  3757); GLM's `vision_reclaim` frees the kLent slots for the decode's misses (src/core/glm_prefill.cu:1881-
  1911). None has the restore-after-overwrite-with-silence window; "fix only what is proved" holds - only
  ling changed.
- **Step 1's claims** re-checked: the elastic gate (ling_model.cu:1354-1384), the `--parallel` refusal with
  the cache off (ling_model.cu:1416-1419), setup.py's silence on elastic, and saguaro.py:16699 mirroring
  APU-ness into the fit verdict only. All as reported.

## Findings by severity

None blocking, none major. Nits:

- **N1** (trivial): src/ling/ling_slot_restore.hpp has no trailing newline (the diff's "\ No newline at end of
  file"). Cosmetic; a follow-up commit can add it.
- **N2** (noted, accepted): no switch for the fix, against RULES' "every change behind its own switch" read
  literally. The report's reason (REPORT:106-108) is the right one for a failure-path correctness fix with a
  bit-identical success path - a switch that could re-enable silent wrong answers would be worse than none.
  Recorded here so the manager sees the deviation was weighed, not missed.
- **N3** (observation): the test covers the shared rule, not the three call sites' wiring (GPU-internal);
  the card runs below are what close that gap. Not a defect of this branch - no CPU test can reach those
  sites.

## Plan conformance

| PLAN item | Status | Where |
|---|---|---|
| 1. Prove the fault in the released src/ling code; say who can meet it (which configs switch the elastic cache off, whether setup ever does) | done | commit 729554887b; REPORT §Step 1 (ling_model.cu:5633-5698, 6613-6636, 6678-6706; gate :1354-1384; setup.py silent; saguaro.py:16699) - claims re-verified first-hand |
| 2. Fix: a slot counts as an expert only after its bytes were read; a failed read ends the request with a clear error, the slot stays free, read again later | done | commits 0e1e5f6ff7 + bae01cde31; src/ling/ling_slot_restore.hpp + the three sites (ling_model.cu:5666-5705, 6622-6661, 6705-6744) - verified above |
| 3. The same pattern in ds4, hy4, ik2, mm3, GLM: list each place, fix only what is proved | done | REPORT §Step 3; all five places listed and proved safe at their lines (spot-checked first-hand); none changed, as proved |
| 4. A test that fails without the fix (a fake file that fails once) | done | commit 4164c21dfa; tests/ling_unit_test.cpp part 16 `test_slot_restore_fake_file` - ran, ALL PASS rc 0. Against the released tree the test's subject (the header) does not exist; the part-16 contrast pins the released mark-before-read behaviour as the defect, which is the strongest form available for a rule extracted into a new header |
| REPORT-ling-prompt-slot-143.md | done | commit 729554887b (+ the 2-line refinement bae01cde31) |

No item missing or deferred. No test changed from "answered" to "refused/fails"; no assertion weakened
(part 16 is new; the existing parts are untouched - the diff adds one call in main and the new function).
Commit hygiene: no Co-Authored-By / Claude-Session / Assisted-by trailers in any of the four commits
(git log trailers checked). CHANGELOG carries the 1.4.3 bullet (CHANGELOG.md:16-18).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; the change is a
failure-path correctness fix - no SPEC rule id governs it. D-069 from the brief checked: no card-product-name
decision anywhere in the diff).

## Verification run here (CPU only)

- CUDA build of the changed targets, forced: deleted `scratch/cuda-build/.../ling_model.cu.o` and rebuilt
  `saguaro-ling` + `ling_unit_test` with `nice -n 10 ninja -j 6` (configure: nvcc /usr/local/cuda-13.1/bin/
  nvcc, CMAKE_CUDA_ARCHITECTURES=75) - ling_model.cu recompiled, saguaro-ling linked, rc 0.
- HIP: -fsyntax-only through the two changed files' own compiles from
  scratch/hip-syntax/configure/compile_commands.json (the 680-entry configure; its full sweep not run - the
  integration runs it once): src/ling/ling_model.cu and src/ling/ling_main.cu (the changed ling_model.hpp and
  the new ling_slot_restore.hpp ride in these two TUs) - both OK. tests/ling_unit_test.cpp has no HIP part:
  it is not in the HIP database (a CPU-only module) - no HIP check needed, as the report says.
- Test module the plan names, run once: `scratch/cuda-build/ling_unit_test` - ALL ling_unit_test PASSED,
  rc 0, including the new part 16.

## GPU tests left to the manager (none run here - the cards serve other work)

1. Card run, elastic off (SAGUARO_LING_ELASTIC_KV=0), experts on the SSD tier, long prompt (> prefill block),
   one tail-restore read forced to fail (drive error or injected fault): expect the request to end with
   "ling prefill: layer N expert M read failed at the tail restore - the slot stays free; the next request
   reads the expert again", the engine to stay up, and the next request to read the expert again and answer
   correctly.
2. The same for a picture request (encode_image): "ERR ... ling vision: ... read failed after the picture ...",
   then the next request re-reads; and for VRECLAIM: "ERR ...", then the next request re-reads.
3. Happy-path regression: a long prompt with elastic off and no injected fault - output bit-identical to the
   released build (the success path is unchanged by construction; the card run is what proves it).
4. DS4_CHECK_LEND / SAGUARO_HY4_LEND_FAULT=once are unchanged by this job (no code changed in those engines) -
   listed only because step 3's verdicts rest on those paths.