# REPORT-card-prompt-reserve

Task: the card check of qfn-prompt-reserve (branch saguaro/q1-qfn-prompt-reserve) on mangonel's 4x T4 with the
VRAM holder - rc1's failure must now start smaller or refuse with one clear line (never die at prompt-path
init), and on FREE cards the cache sizes, solo tok/s and a 32K read must equal dev's. Plan:
./PLAN-card-prompt-reserve.md. This worktree: saguaro/q1-card-prompt-reserve @ ec20e9978 (the dev tip at the
run).

Situation: the plan's two acceptance arms are on-card GPU runs, and this run's rules forbid them (no GPU
binary, no engine, no nvidia-smi; nothing outside the worktree read, listed or written). The card batch is
therefore handed to the manager, listed below. What this run did instead: verified the code under test
staticly, in-worktree, against the plan's acceptance criteria and the task review's claims; compile-checked
the change's unit test (build only); and did the merge due diligence for the drift since the branch's base -
which the plan's second arm ("must equal dev's") needs a decision on. No code was edited.

## State of the task under check (verified in-worktree, git only)

- Branch saguaro/q1-qfn-prompt-reserve, tip 44c04a2f9 (2026-12-06 21:56 -0800), base 0c4602e87 (the
  saguaro/dev tip at the cut; an ancestor of this worktree's HEAD). Exactly three commits: beca19411 (the
  code), d247bac3a (REPORT-qfn-prompt-reserve.md), 44c04a2f9 (REVIEW-RESULT.md, verdict MERGE-WITH-NITS).
  Zero attribution lines across the three (grep of the commit bodies).
- The diff under test (beca19411): three files, +137/-6 - engines/qfn/src/program/generate.cpp (+71/-6: the
  stage-cache reservation in the sizing loop, the own_fits failure line),
  engines/qfn/include/strata/program/split_rules.hpp (+32: loan_slots :180, below_loan_floor :187-190,
  prompt_reserve_bytes :195), engines/qfn/tests/program/split_rules_test.cpp (+34: the new block :143-177).
  serve/ untouched by the diff.
- The plan's repro pointers (the /data/llm/saguaro-rc-vram holder + w2b/w2c, the int-134 card RESULT.md, the
  mangonel harness win3.sh/win4.sh) are outside this worktree and were not read under this run's rules; the
  card batch below carries the plan's and the task's own description of them.

## What this run verified (CPU-only, in-worktree; file:line at beca19411 unless noted)

1. The fix's mechanism against the plan's first acceptance criterion ("start smaller or refuse with one clear
   line, never die at prompt-path init"):
   - Start smaller: the gate `multi_gpu && pf_borrow && !st.profile.empty()` (generate.cpp:7913 - the one
     shape that sizes a stage cache with split_pf_mib = 0, :5275-5276); below_loan_floor on the sized cache
     checked at 256 tokens (:7921); reserve = bytes_needed(512) + 512 MiB (:7922); `room -= reserve` then
     refill (:7948-7949) - the cache shrinks and the free VRAM left for the prompt path is >= the reserve by
     construction (room is the cudaMemGetInfo free net of the holdbacks, stage_room :5336-5348).
   - Refuse with one clear line: `room - reserve <= 0` (:7926) prints ONE stderr line naming the card
     (st.dev), the free VRAM (%.2f GiB free of %.2f), what the prompt path needs (the 512-token buffers +
     512 MiB headroom, the room left after the session/windows, the cache's shortfall against the floor), and
     what to change (a smaller --max-context, --vision no, close other GPU programs), and returns 1 (:7939) -
     matching the other start refusals' shape.
   - Never die at prompt-path init: the reservation covers kLastResort = 512 (the bottom of kStepChunks,
     :10435 {6144 ... 1024, 512} - the smallest chunk own_fits and init must afford) plus kPfHeadroom = 512
     MiB (matching own_fits's kHeadroom, :10440 vs :7916); own_fits now says why it fails when no smaller
     chunk fits either (:10472-10479, where before the card/need/free figures were read and dropped); the #841
     open-retry loop (:7957) only shrinks the cache further, never touching the reserve.
2. The floor and reservation are the codebase's own rules (the review's central claim, re-verified site by
   site): below_loan_floor's `k <= 0 || k + 128 > slots` (split_rules.hpp:189) mirrors the fits_one sites
   generate.cpp:5571, 5614, 9189, 10105, 14310 and #496's single-GPU min_slots (:7478-7479); the 256-token
   floor is the lend scan's bottom (kAutoChunks ends 256, :9183/:10152; the explicit scans `c >= 256`,
   :5590/:9249/:10162); the priced stage/session/device (st.ss/st.dev, :7918-7919) are the ones own_fits
   (:10449) and init (:10415) use, and st.ss is set before the sizing loop (:6090 session_init);
   bytes_needed is pure arithmetic (count_only, prefill.cpp:2838-2846 - "the same allocation sequence as
   init, counted"), so the unconditional avg/cn_floor/cn_run/k_est reads (:7917-7920) are side-effect-free
   and consumed inside the gate. The review's LOW finding 1 ordering confirmed: at the sizing loop (:7863)
   the ring is still the default rule (pinned_ring, prefill.cpp:356-360); the first set_ring_budget is
   generate.cpp:9182 and decide_split_ring :9696, both after; bytes_needed grows with the ring
   (prefill.cpp:2883-2885, stage_slots * MAXBLOB) - so the reservation suffices while the ring at
   own_fits/init time is <= the default read at sizing: true in the below-floor scenario (ring_room clamps
   at 0, :10130-10144; the 96-slot override, :9648-9652) but not provable for every pack off-card. GPU test
   1 is the on-card confirmation.
3. The plan's second arm, statically ("on FREE cards ... must equal dev's"): with the gate false, or the
   gate true but the cache able to lend (below_loan_floor false, :7921), the new block is skipped and
   fill_sized(room) (:7899) reproduces the original inline loop exactly (same body, same `used + b > r`
   break; sized/used freshly declared, so the lambda's clear/reset is a no-op on the first call). No new
   lock, no new thread; the prints are sequential start-up (sizing loop :7863; the parallel stage fills are
   later, :8009); OnDevice (:7879) is in scope at the cudaMemGetInfo (:7924), so the free figure is this
   card's; all prints go to stderr, the file's convention.
4. Build-only compile check (no test run - see below): split_rules.hpp + split_rules_test.cpp extracted from
   beca19411 into scratch/card-prompt-reserve/ and compiled `g++ -std=c++20 -Wall -Wextra
   -I scratch/card-prompt-reserve/include`: rc 0, zero warnings. The binary was built and NOT run.
5. Review nits re-verified: the cudaMemGetInfo at :7924 ignores its return, against the house pattern that
   checks it (stage_room, :5338-5341) - a failure would print "0.00 GiB free of 0.00" in the refusal line
   exactly when the card is sickest; the changed lines do add the pre-existing, HIP-mapped
   cudaMemGetInfo/cudaGetLastError (40 and 91 uses in the file - the review's counts, confirmed), so
   check_hip_compat's rc 0 stands; the own_fits line's "that card's expert cache left no room" misleads in
   the CUDA0-residual case (there the card was simply short).
6. Drift since the branch's base, and merge due diligence (the second arm's comparison base):
   - dev has moved 237 commits ahead of 0c4602e87 (this worktree's HEAD ec20e9978): engines/qfn 79 files,
     +9530/-238; generate.cpp +797/-25; split_rules.hpp and split_rules_test.cpp unchanged on dev.
   - The sizing-loop region survives on the current dev, shifted: the #841 comment :8060, the original fill
     loop :8056 (`used + b > room`), the floor-rule sites :5716/:10228; the reservation itself is not on dev
     (as expected - it is the branch's change).
   - `git merge-tree HEAD saguaro/q1-qfn-prompt-reserve`: rc 0, no conflicts; the merged tree keeps the
     reservation (generate.cpp carries both qfn-prompt-reserve comments, split_rules.hpp's
     prompt_reserve_bytes present). The branch merges/rebases onto the current dev cleanly.
   - Consequence for the card batch: comparing the branch build against the CURRENT dev build on free cards
     would charge the 237-commit drift to the reservation. The arm is meaningful against the branch's base
     build (0c4602e87) or against the branch merged onto the current dev (clean per merge-tree). The
     manager's choice; both are listed in the GPU batch.

## Tests run and their results

- No test module was run. This run's rules permit running only the test modules the plan names;
  PLAN-card-prompt-reserve.md names none (its checks are the on-card batch below). The change's unit test was
  therefore compile-checked, not run (item 4 above); the review's prior run is cited from git history, not
  re-done here.
- Build-only: split_rules_test compiled clean from beca19411's committed source (rc 0, zero warnings under
  -Wall -Wextra).
- Cited from the task's own history (those artifacts live in another worktree's scratch/, outside this run's
  readable scope): the review rebuilt and ran split_rules_test -> rc 0, "split_rules_test: ok", including the
  new block (the reproduction's shape: 1.7 GiB at ~1.4 MiB/slot = 1244 loan slots; a 1371-slot cache is
  below the floor, 1372 is not - the CHECKs at split_rules_test.cpp:159-161); tools/check_hip_compat.py
  rc 0; tools/check_pre75.py rc 0 over 176 Pascal-tier sources; the coder's sm_75 build via tools/build.py
  rc 0 ("the engine: 8 files, 8:36 min", saguaro-qfn linked, the binary postdating beca19411, the one
  generate.cpp warning the base's own unused `w` at :17091).
- No GPU binary, no engine, no nvidia-smi. Nothing outside the worktree read, listed or written; temp files
  under scratch/ (gitignored).

## GPU tests left to the manager (the plan's card batch; none run here)

Per the plan's CARD RULES (unverifiable from this worktree, passed on as written): mangonel's cards only via
the int-134 card harness's win3.sh (or win4.sh once harness-flock lands) - it holds mangonel's agents,
CLAIMs /tmp/gpu-status, stops llama-swap, clock-locks and ALWAYS restores; check /tmp/gpu-status first and
wait if another CLAIM is there; each window <= 15 min with >= 5 min of production between; stop every server
started. Mortar cards: ssh with the run's agent socket, CLAIM its /tmp/gpu-status, `sudo -n systemctl stop
saguaro` only if active and start it again after, own port 8091+ and paths. Never touch /opt/llm/saguaro or
Paul. Method per docs/BENCHMARKING.md (interleave arms, rotate order). Results to plans/q1/<task>/RESULT.md
(not in git).

1. (The plan's first arm) The rc1 gate reproduction with the VRAM holder: --max-context 1048576, 4x T4 layer
   split, the holder (~70% per card, the w2b/w2c setup). Expected: the refusal line ("refusing to start -
   the prompt path cannot run on this card: ...") or a start with shrunken stage caches ("reserving the
   prompt path's own ... MiB" lines) - never "device buffers ... do not fit" at prompt-path init. Watch
   CUDA0 here: it is the disclosed residual (open question 1). On a reserved card, also confirm own_fits(512)
   passes and init fits with the ring the lend scan actually chose (the review's LOW finding 1).
2. (The plan's second arm) Production's shape unchanged on FREE cards: a healthy layer-split rig without the
   holder - the cache sizes, solo tok/s and a 32K read equal dev's. Comparison base: the branch's base
   (0c4602e87) build, or the branch merged onto the current dev (merge-tree clean) - NOT the current dev
   build against the unmerged branch (the 237-commit drift would contaminate the arm; see drift item above).
   No "reserving" line on a free card; the single-GPU and --no-prefill-borrow / SAGUARO_SPLIT_OWN shapes are
   untouched by the gate.
3. The own_fits line (generate.cpp:10474): a run where a stage's own buffers do not fit and no smaller chunk
   fits either - the new line should name the card, the need and the free figure.
4. The 256-lendable window, if such a rig is at hand (a stage cache that can lend 256 but not 512):
   behaviour must be exactly the old one (the scan picks <= 256, loans hold, the #448 warning) - the case
   the floor-at-256 (not 512) is designed to preserve.
5. The HIP build on a ROCm host (compile-only was checked via check_hip_compat.py at the review; no ROCm on
   this host, and no nvcc either).

## Open questions

1. Scope (the task report's open question 1, the review's scope note): the fix reserves the STAGE caches.
   CUDA0's cache - and a stage card above the floor on a mixed rig - is not: when one below-floor card forces
   the lend scan to 0, every participant loses its loan and must afford its own buffers, and an above-floor
   card's reserve may still be short of a large need. That residual death now says why (the own_fits line,
   :10474), but closing it fully would need the reservation on CUDA0 too, which is sized before the stages
   can see their floors (the search's L1 gate is the only place that prices the whole rig). Settled by GPU
   test 1; left to the plan's author.
2. The reservation is a floor, not a cap: own_fits still picks the largest chunk that fits, so a reserved
   card may read at 1024 or more when the reserve's slack allows. Intended ("start smaller" is the
   guarantee); noting it because the log line names 512.
3. The floor check prices the loan with the average blob bytes of the sized slots (the L1/L2 gates' own
   approximation; a native pack's per-layer blobs and the slot guard are approximated the same way there).
4. The ring-budget coupling (review LOW finding 1): the reservation suffices only while the ring at
   own_fits/init time is <= the default ring read at sizing - true in the below-floor scenario, not provable
   for every pack off-card. GPU test 1 is the on-card confirmation.
5. The free-card arm's comparison base (the drift): the manager's choice between the base build and a merge
   onto the current dev (merge-tree says clean). Whichever is chosen, the two builds must differ ONLY by
   beca19411 for the arm to mean what the plan says.
6. The reproduction's outputs (the holder, w2b/w2c.out, the int-134 card RESULT.md) are outside this
   worktree and unreadable under this run's rules; the fix was verified against the plan's description of
   them and the code's own gates (#496's min_slots, the L1/L2 probes, fits_one), which the plan cites.
7. Review nits outstanding (cosmetic, not held against the change): the cudaMemGetInfo return ignored at
   :7924; the own_fits line's wording in the CUDA0-residual case; the task report's "changed lines add no
   CUDA name" phrasing.

## What changed (files)

Nothing but this report. No code edited, no engine built or run, serve/qfn_engine.py untouched - the brief's
extractor paths (engines/qfn/serve/server.py, tools/saguaro/extract_qfn_engine.py) do not exist in this tree
(3b064de7d deleted the generator; the task review verified the absence), so the generated-file rule is not
engaged; the change under test is engine-side only.

- REPORT-card-prompt-reserve.md (this file, new; force-added past the shared info/exclude that names it -
  the house way for the task's reports).
- scratch/card-prompt-reserve/ (gitignored): the extracted files under test (split_rules.hpp,
  split_rules_test.cpp, generate.cpp, prefill.cpp), the compile log, the merge-tree output.
- The PLAN file is left uncommitted (house precedent). The run's steps 1-4 (state of the task under check,
  the build-only check, the static verification, the drift/merge due diligence) changed no tracked file -
  scratch/ is gitignored - so this report is the run's only commit. No attribution lines.