# REPORT-qfn-prompt-reserve (1.3.5)

Plan: ./PLAN-qfn-prompt-reserve.md. Branch: saguaro/q1-qfn-prompt-reserve, base 0c4602e87 (saguaro/dev tip at
the run). One code commit: beca19411. No GPU was run and no engine was run; the manager's card check with the
VRAM holder is listed below.

## What changed

The 1.3.4-rc1 gate's failure: with --max-context 1048576 on a 4x T4 layer split the prompt path needs ~1.7 GiB
on every stage card (Prefill::bytes_needed: K/V staging + buffers, whatever the chunk size). With pf_borrow the
split sizes its stage caches with no room held for the prompt path (split_pf_mib = 0, generate.cpp:5275), so a
cache can come out below the loan floor (the loan's slots + the 128 a loan keeps, serve's fits_one rule). A cache
below it cannot lend ANY chunk the lend scan reaches (the scan's bottom is 256 tokens, kAutoChunks / the explicit
scan's `c >= 256`), the scan returns 0, every stage falls back to buffers nothing reserved (generate.cpp:10312,
o.prefill_chunk = 1024), and the engine dies in prompt-path init ("device buffers ... do not fit", the card left
with a few MiB); serve's own_fits pre-check failed silently (the card, the need and the free figure were read and
dropped unless a smaller chunk happened to fit).

Three files, one commit (beca19411):

1. engines/qfn/src/program/generate.cpp:7900-7951 - the stage-cache reservation, in the stage-cache sizing loop
   (where `room = stage_room(st.dev, true, false)` and the profile fill happen). Gated on
   `multi_gpu && pf_borrow && !st.profile.empty()` - the only shape that sizes a cache with no room for the prompt
   path. When the sized cache would come out below the loan floor (below_loan_floor at 256 tokens - the bottom of
   the lend scan, the same floor the single-GPU sizing holds with #496's min_slots), the card reserves the prompt
   path's own bytes_needed BEFORE the cache is sized and the cache is refilled into the smaller room (the cache
   shrinks; the prompt path then reads in its own buffers). The reservation covers 512 tokens - the bottom of
   kStepChunks, the smallest chunk own_fits and init must afford - plus own_fits's 512 MiB headroom, so
   own_fits(512) passes on the reserved card whatever the rest of the rig does. If the card cannot even hold the
   reservation (room - reserve <= 0), the start refuses with one clear line naming the card, the free VRAM
   (%.2f GiB free of %.2f), what the prompt path needs (the 512-token buffers + 512 MiB headroom, the room left
   after the session/windows, and the cache's shortfall against the floor) and what to change (a smaller
   --max-context, --vision off, close other programs that use the GPU), and returns 1. The fill loop moved into a
   `fill_sized` lambda so the same fill runs on the shrunk room; with the reservation the #841 open-retry loop
   then opens the shrunken cache as usual. A card whose cache can lend is untouched - the new path engages only
   below the floor, so free cards and production's shape do not move (no log line, same cache sizes, same speed).

2. engines/qfn/src/program/generate.cpp:10471-10479 - own_fits now says why it fails: when no smaller chunk fits
   either, the failed card, the need, the free figure and the 512 MiB headroom rule are printed ("the prompt
   path's own buffers do not fit: ..."), where before the numbers were read and dropped.

3. engines/qfn/include/strata/program/split_rules.hpp:167-197 - the planner arithmetic off-card: `loan_slots`
   (ceil(need / avg slot bytes), -1 when the average is not a size), `below_loan_floor` (fits_one's rule:
   k <= 0 || k + 128 > slots) and `prompt_reserve_bytes` (need + headroom), with the convention documented (the
   floor at 256 = the lend scan's bottom / #496's min_slots; the reservation at 512 = kStepChunks's bottom).

engines/qfn/tests/program/split_rules_test.cpp:143-177 - the unit tests for that arithmetic (the test module the
plan names; no new CMake target - split_rules_test is already registered, engines/qfn/CMakeLists.txt:399).

Why the floor is checked at 256 and the reservation priced at 512: a cache below the 256 floor forces the lend
scan to 0 (its bottom), which is the plan's failure trigger; a cache that can lend 256 but not 512 keeps today's
behaviour (the scan picks <= 256, loans hold, the #448 warning says so) - checking the floor at 512 would shrink
such a card's cache and could turn that working run into the fallback, against "production's shape must stay
identical". The reservation covers 512 because that is the smallest chunk serve's own-buffer path must afford
(kStepChunks's bottom, own_fits's step-down floor): free after the reserved card's cache >= reserve + need(512) +
512 MiB, so own_fits(512) passes and init at 512 fits with the headroom the GEMM libraries need.

## Tests run and their results

All CPU-only. No GPU binary was run; the engine was built but not started.

- split_rules_test (the plan's named module, off-card): built standalone
  `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include engines/qfn/tests/program/split_rules_test.cpp` into
  scratch/qfn-prompt-reserve/, run: ok - every CHECK passes, including the new block (the floor's edges at
  loan + 128: a 1371-slot cache is below, 1372 is not, for the reproduction's 1.7 GiB at ~1.4 MiB/slot = 1244
  loan slots; the empty cache, the average that is not a size, k <= 0; the reservation arithmetic), and the
  pre-existing #1616/#1440/#2007/#2644 checks.
- QFN sm_75 build into a NEW dir, under nice -n 19 (the plan's build step):
  `nice -n 19 /opt/llm/saguaro/.venv/bin/python tools/build.py scratch/qfn-prompt-reserve/build-t4` - rc 0,
  "the engine: 8 files, 8:36 min", saguaro-qfn linked at scratch/qfn-prompt-reserve/build-t4/qfn/saguaro-qfn
  (cmake Release, -DCMAKE_CUDA_ARCHITECTURES=75, the setup's own flags via tools/build.py; the tool fetched the
  pinned llama.cpp into third_party/ first). The compilers' log (build-engine.log, in the worktree) carries one
  warning from generate.cpp - the base's own unused `w` at :17091, pre-existing (a prior review of this branch
  noted it), far from the changed lines; none from the changed code or from split_rules.hpp. The binary postdates
  the commit, so the build compiled the committed state.
- tools/check_hip_compat.py: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, and no void* arithmetic"; the tool's own SyntaxWarning is pre-existing). The changed lines add no CUDA
  name, and generate.cpp compiles for HIP's host side through the same source.
- tools/check_pre75.py: rc 0 over 176 Pascal-tier sources (the changed lines add no sm_70+ intrinsic).

## GPU tests left to the manager (none run here)

1. The rc1 gate reproduction with the VRAM holder (the plan's card check): --max-context 1048576, 4x T4 layer
   split, another process holding ~70% of each card (the /data/llm/saguaro-rc-vram holder). Expected: either the
   new refusal line ("refusing to start - the prompt path cannot run on this card: ...") when the reservation
   cannot fit, or a start with shrunken stage caches and the prompt path on its own buffers ("reserving the prompt
   path's own ... MiB" lines) - never "device buffers ... do not fit" at prompt-path init.
2. Production's shape unchanged: a healthy layer-split rig without the holder (free cards, ordinary
   --max-context): no "reserving" line, the same cache sizes and boot speed as before (the new path engages only
   below the floor); the single-GPU and --no-prefill-borrow / SAGUARO_SPLIT_OWN shapes are untouched by the gate.
3. The own_fits line: a run where a stage's own buffers do not fit and no smaller chunk fits either - the new
   "the prompt path's own buffers do not fit: ..." line should name the card, the need and the free figure.
4. The 256-lendable window, if such a rig is at hand (a stage cache that can lend 256 but not 512): behaviour
   must be exactly the old one (the scan picks <= 256, loans hold, the #448 warning).
5. The HIP build on a ROCm host (no ROCm here): compile-only was checked via check_hip_compat.py.

## Open questions

1. Scope: the plan's fix names the STAGE caches, and that is what is reserved. CUDA0's cache (and a stage card
   above the floor on a mixed rig) is not: when the scan collapses to 0 - which any below-floor card forces -
   every participant loses its loan and must afford its own buffers, and an above-floor card's ~700 MiB reserve
   may still be short of a large need. That residual death now at least says why (the own_fits line above, the
   L2 probe's diagnosis, and the init loop's existing "too little free VRAM" advice), but closing it fully would
   need the reservation on CUDA0 too - CUDA0 is sized before the stages, so it cannot see their floors at its
   sizing point; the search's L1 gate is the only place that prices the whole rig. Left to the plan's author.
2. The reservation is a floor, not a cap: serve's own_fits still picks the largest chunk that fits, so a reserved
   card may read at 1024 or more when the reserve's slack allows (the 512-token buffers + headroom are what is
   guaranteed). Intended ("start smaller" is the guarantee); noting it because the log line names 512.
3. The floor check prices the loan with the average blob bytes of the sized slots (the L1/L2 gates' own
   approximation; a native pack's per-layer blobs and the slot guard are approximated the same way there).
4. The reproduction's outputs (/data/llm/saguaro-rc-vram/scratch/card.py, holder.py, w2b.out, w2c.out) are
   outside this worktree and unreadable under the run's rules; the fix works from the plan's description of them
   and the code's own gates (#496's min_slots, the L1/L2 probes, fits_one), which the plan cites.

## Housekeeping

- serve/qfn_engine.py untouched: the change is engine-side only. (The extractor path named in the brief -
  engines/qfn/serve/server.py + tools/saguaro/extract_qfn_engine.py - does not exist in this tree; 3b064de7d
  deleted the generator, a prior review recorded the same, and there was nothing to extract.)
- Commits: beca19411 (the three files above, named-path add). This report commits after it. No attribution
  lines. scratch/ (gitignored) holds the build dir, the build log and the standalone test binary.