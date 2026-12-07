# REVIEW-RESULT - qfn-prompt-reserve (1.3.5)

VERDICT: MERGE-WITH-NITS

The change does exactly what the plan's fix section scopes (reserve the prompt path's own bytes on a layer
split's STAGE card whose cache would come out below the loan floor, or refuse clearly at start), the
feature-OFF path is byte-identical, the new planner arithmetic is unit-tested and passes, and the engine
builds clean with no new warnings. No correctness bug found. The findings below are all LOW / cosmetic;
the one residual that could still kill a run (CUDA0 / above-floor cards on a mixed rig) is outside the
plan's scope and is disclosed by the report as its open question 1 - the manager's GPU reproduction is
the place it gets settled.

Range reviewed: `git diff 0c4602e872a2b4e86fc0faba7f5ae5af103576f6..HEAD` = beca19411 (the code: three
files) + d247bac3a (REPORT-qfn-prompt-reserve.md). Against PLAN-qfn-prompt-reserve.md and
REPORT-qfn-prompt-reserve.md.

## Findings by severity

### LOW

1. The reservation and the prompt path price `bytes_needed` with the streamed-ring budget read at
   different points, an implicit coupling worth one on-card confirmation. The reservation prices the
   prompt path's buffers with `Prefill::bytes_needed(g, st.ss, 512, ...)` at generate.cpp:7919, where the
   ring is still the default rule (`ring_slots` -> `pinned_ring`, prefill.cpp:358-360: no
   `set_ring_override`/`set_ring_budget` has run yet - the first `set_ring_budget` is generate.cpp:9182
   and `decide_split_ring` is generate.cpp:9696, both after the sizing loop at generate.cpp:7863). The
   prompt path's own check and init price the same chunk with the ring those later calls set
   (`own_fits` generate.cpp:10449, `st.sp.init` generate.cpp:10415). `bytes_needed` grows with the ring
   (prefill.cpp:2883-2885, `stage_slots * MAXBLOB`), so the reservation is sufficient only while the ring
   at own_fits/init time is <= the default ring read at sizing. In the below-the-floor scenario that is the
   case in the safe direction - a cache under the loan floor has little lendable tail, so the lend scan's
   `ring_room` (generate.cpp:10130-10144) and `decide_split_ring`'s 96-slot override (generate.cpp:9650,
   split_ring_slots -> 96 at res_share >= 0.75) are both <= the default - but I could not prove the
   direction for every pack/pinned-share off-card. Not a defect on the evidence; flagged so the manager's
   GPU test 1 (the rc1 reproduction) explicitly confirms a reserved card starts and `own_fits(512)` /
   `init` fit rather than assuming it.

### NIT

2. generate.cpp:7924 `cudaMemGetInfo(&fb0, &tb0)` ignores its return, unlike the house pattern at
   generate.cpp:5339 (stage_room checks it and prints `free memory: <err>`). If it ever fails, fb0/tb0
   stay 0 and the refusal line reads "0.00 GiB free of 0.00"; the `(void) cudaGetLastError()` at :7925
   then swallows the sticky error. Cosmetic, in a path that is already a refusal, but the numbers in the
   one clear line the plan asks for would be wrong exactly when the card is sickest.

3. REPORT wording, generate.cpp region: the report says "The changed lines add no CUDA name", but the
   changed lines do add `cudaMemGetInfo` / `cudaGetLastError` (generate.cpp:7924-7925). Those are
   pre-existing, already-HIP-mapped runtime names (40 and 91 uses in generate.cpp respectively), so
   check_hip_compat still passes (I re-ran it, rc 0) - the substance is right, the phrasing is imprecise.

4. The new own_fits failure line, generate.cpp:10474-10478, ends "that card's expert cache left no room
   for them". True for the common case, but in the residual the report's open question 1 names (a CUDA0 /
   above-floor card the reservation does not cover) the cache did not "leave no room" - the card was simply
   short. Slightly misleading in exactly the case the line is newest; acceptable for now.

## Checks that passed (file:line)

- Correctness of the reservation mechanism. The gate is `multi_gpu && pf_borrow && !st.profile.empty()`
  (generate.cpp:7913) - the only shape that sizes a stage cache with no room for the prompt path
  (`split_pf_mib = 0` under borrowing, generate.cpp:5275-5276). When the sized cache is below the floor,
  `room -= reserve; fill_sized(room)` (generate.cpp:7948-7949) shrinks the cache so that, by construction,
  the free VRAM left for the prompt path is >= `reserve` (`used <= room - reserve` after the refill, and
  `room` is `cudaMemGetInfo` free net of the existing holdbacks, generate.cpp:5336-5348). The refuse path
  (generate.cpp:7926-7939) fires only when `room - reserve <= 0` and returns 1, matching the other start
  refusals (generate.cpp:6092, 7972). The #841 open-retry loop (generate.cpp:7957-7968) only shrinks the
  cache further, never touching the reserve, so the guarantee survives a failed open. No overflow:
  `reserve = cn_run + 512 MiB` and the `room - reserve > 0` guard precede the subtract.
- The floor is the codebase's own. `below_loan_floor`'s `k <= 0 || k + 128 > slots`
  (split_rules.hpp:187-190) mirrors serve's `fits_one` rule (generate.cpp:5571, 9189, 5614, 14310) and
  #496's single-GPU `min_slots = ceil(bytes_needed(256)/blob) + 128` (generate.cpp:7478-7479). The 256-token
  floor is the lend scan's bottom (`kAutoChunks` ends 256, generate.cpp:9183/10152; the explicit
  `c >= 256`, generate.cpp:5590/9249/10162), so a cache below it forces the scan to 0 - the plan's failure
  trigger. The 512-token reservation is the bottom of `kStepChunks` (generate.cpp:10435) and the headroom
  matches `own_fits`'s `kHeadroom = 512 MiB` (generate.cpp:10440 vs `kPfHeadroom`, generate.cpp:7916). The
  stage/session/device the reservation prices (generate.cpp:7918-7919, `st.ss`/`st.dev`) are the same ones
  `own_fits`/`init` use for that stage (generate.cpp:10449, 10415), and `st.ss` is initialised before the
  sizing loop (generate.cpp:6090).
- Feature-OFF path byte-identical. With the gate false, or the gate true but the cache able to lend
  (`below_loan_floor` false, generate.cpp:7921), the new block is skipped and `fill_sized(room)`
  (generate.cpp:7899) reproduces the original inline loop exactly (same body, same `used + b > r` break;
  `sized`/`used` are freshly declared at generate.cpp:7886-7887 so the lambda's clear/reset is a no-op on
  the first call). The unconditional `avg`/`cn_floor`/`cn_run`/`k_est` reads (generate.cpp:7917-7920) are
  pure arithmetic with no side effect (`bytes_needed` is `count_only`, prefill.cpp:2844-2845) and are all
  consumed inside the gate, so no unused-variable warning (confirmed by the clean build log).
- Locks / threads / stdout. No new lock or thread. The reservation prints (generate.cpp:7927, 7941) are in
  the sequential per-stage sizing loop (generate.cpp:7863); the parallel stage fills are later
  (generate.cpp:8009). The own_fits line (generate.cpp:10474) is start-up, single-threaded, and the
  step-down loop uses separate `d2/n2/f2` (generate.cpp:10462-10464) so the printed `dev/need/fb` are the
  original chunk's failure figures. `OnDevice on(st.dev)` (generate.cpp:7879) is still in scope at the
  `cudaMemGetInfo` (generate.cpp:7924), so the free figure is this card's. All prints go to stderr, the
  file's convention.
- Generated file. serve/qfn_engine.py is untouched by the diff (only REPORT + split_rules.hpp +
  generate.cpp + split_rules_test.cpp change) and is the source, not a generated artifact: 3b064de7d
  ("serve/qfn_engine.py is the source; delete Strata's dead server") removed the generator and
  engines/qfn/serve, so the brief's `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`
  do not exist (verified absent). The report discloses this correctly; the change is engine-side only, so
  there was nothing to extract. The generated-file rule is not engaged.
- Tests really exercise the change. split_rules_test.cpp:143-177 checks the three new functions
  (split_rules.hpp:180-197) at the edges that matter: the ceil rounding, the -1 non-size average, `k <= 0`,
  and the reproduction's shape (1.7 GiB at ~1.4 MiB/slot -> 1244 loan slots; a 1371-slot cache is below the
  floor, 1372 is not). I rebuilt it from the committed source
  (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`, clean, no warnings) and ran it: rc 0,
  "split_rules_test: ok", the new block prints its 1244/1371/1372 line. The module is registered at
  engines/qfn/CMakeLists.txt:399-401 (no new target needed, as the report says). The integration (sizing
  loop, reservation, refusal) needs a card and is left to the manager, per the plan's "off-card where
  reachable".
- Build. The coder's sm_75 build is verified through its artifacts rather than re-run: build.log shows rc
  ok, "the engine: 8 files, 8:36 min"; the linked binary (scratch/qfn-prompt-reserve/build-t4/qfn/
  saguaro-qfn, 21:30) postdates the code commit beca19411 (21:20), so it compiled the committed state;
  build-engine.log carries exactly one generate.cpp warning - the base's own unused `w` at generate.cpp:
  17091, untouched by the diff - and none from the changed lines (78xx/79xx/104xx) or split_rules.hpp.
- No outside paths, no secrets. The code diff has no absolute path outside the repo and no credential-like
  string (the only "token" hits are the domain word "-token chunk"). The report's mention of
  /data/llm/saguaro-rc-vram is the manager's VRAM-holder location, context not a code dependency.
- Commits clean. beca19411 adds the three code files by named path; d247bac3a adds REPORT-*.md only. No
  Co-Authored-By / Claude-Session / Assisted-by lines in either.

## GPU tests left to the manager (none run here; I ran no GPU binary, no engine, no nvidia-smi)

Endorsing the report's list, with one addition:

1. The rc1 gate reproduction with the VRAM holder (the plan's card check): --max-context 1048576, 4x T4
   layer split, ~70% held on each card. Expected: the refusal line ("refusing to start - the prompt path
   cannot run on this card: ...") or a start with shrunken stage caches ("reserving the prompt path's own
   ... MiB"), never "device buffers ... do not fit" at prompt-path init. Please also watch CUDA0 here - it
   is the residual in finding-less scope below.
2. Production's shape unchanged on a healthy rig without the holder (free cards, ordinary --max-context):
   no "reserving" line, same cache sizes and boot speed (the new path engages only below the floor); the
   single-GPU and --no-prefill-borrow / SAGUARO_SPLIT_OWN shapes untouched by the gate.
3. The own_fits line: a run where a stage's own buffers do not fit and no smaller chunk fits either - the
   new "the prompt path's own buffers do not fit: ..." line should name the card, the need and the free
   figure (generate.cpp:10474).
4. The 256-lendable window, if such a rig is at hand (a stage cache that can lend 256 but not 512):
   behaviour must be exactly the old one (the scan picks <= 256, loans hold, the #448 warning) - this is
   the case the floor-at-256 (not 512) is designed to preserve.
5. The HIP build on a ROCm host (no ROCm here; check_hip_compat.py and check_pre75.py re-run rc 0).
6. (added) On a reserved card, confirm `own_fits(512)` passes and `init` fits with the ring the lend scan
   actually chose - the on-card check for LOW finding 1.

## Scope note (the residual, disclosed by the report, not a defect of this change)

The plan's fix names the STAGE caches, and that is what is reserved. CUDA0's cache - and a stage card
above the floor on a mixed rig - is not: when one below-floor card forces the lend scan to 0, every
participant loses its loan and must afford its own buffers, and an above-floor card's reserve may still be
short of a large need (REPORT open question 1). Closing it fully would need the reservation on CUDA0 too,
which is sized before the stages can see their floors (the search's L1 gate, generate.cpp:5517+, is the
only place that prices the whole rig). That residual death now at least says why (the own_fits line,
generate.cpp:10474). It is outside the plan's stated fix, so it is not held against this change; GPU test
1 above is where it gets confirmed or refuted on a card.

## What I ran (all CPU-only, one at a time, inside the worktree; temp under scratch/)

- Rebuilt and ran the plan's named module: split_rules_test (g++ -std=c++20 -Wall -Wextra, clean) -> rc 0,
  ok, including the new qfn-prompt-reserve block.
- tools/check_hip_compat.py -> rc 0 (the report's claim; the tool's SyntaxWarning is pre-existing).
- tools/check_pre75.py -> rc 0 over 176 Pascal-tier sources.
- Read the coder's sm_75 build artifacts (build.log, build-engine.log, binary timestamp) rather than
  re-running the 8.5-minute build; confirmed rc ok, the binary postdates the commit, and the only
  generate.cpp warning is the base's pre-existing unused `w` at :17091.
- No GPU binary, no engine, no nvidia-smi. Nothing outside the worktree was read, listed or written; the
  only files I changed are this REVIEW-RESULT.md (force-added past the shared info/exclude that names it,
  the house way for the task's review) and scratch/ artifacts. No code edited, nothing else committed.