# REVIEW-RESULT.md - card-prompt-reserve (local review agent, CPU-only, in-worktree)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978..HEAD` in this worktree (3a32c32cb, one file: REPORT-card-prompt-reserve.md,
+184) against PLAN-card-prompt-reserve.md and that report, and re-verified every factual claim the report
makes - about the repo state, about the code under test (beca19411 on saguaro/q1-qfn-prompt-reserve), and
about the drift/merge situation - independently, with git and one compile-only check. No code was edited, no
test module was run (the plan names none; its checks are the on-card GPU batch, listed below for the
manager), nothing outside the worktree was read, listed or written, no GPU anything was run. The report is
accurate in every claim I could check (each one below, with the evidence), properly scoped (it does not
pretend to have run the card batch), and its GPU hand-off is the right call for a CPU-only run. The code
under test carries no correctness bug that I can find; the nits are the ones the previous review (44c04a2f9,
verdict MERGE-WITH-NITS) left open, all disclosed by the report under review, plus two observations of my own.

## What the diff under review is

ec20e9978..HEAD is exactly one commit, 3a32c32cb, adding REPORT-card-prompt-reserve.md and nothing else
(verified: `git diff --stat ec20e9978..HEAD` = 1 file, +184; `git show --stat 3a32c32cb` same). The plan
(PLAN-card-prompt-reserve.md) is a card-check plan: both acceptance arms are on-card GPU runs (the rc1
reproduction with the VRAM holder; the free-card parity arm), and this run's rules forbade them, so the run
handed the batch to the manager and did the static/merge due diligence instead. The code the report verifies
lives on branch saguaro/q1-qfn-prompt-reserve (tip 44c04a2f9, base 0c4602e87), which is present in this
repo's object store, so every claim about it was re-checked against the committed bytes, not the report's
prose.

## Report claims re-verified (all confirmed)

1. Git state. Branch tip 44c04a2f9 (2026-12-06 21:56:36 -0800), base 0c4602e87, exactly three commits on
   the branch (beca19411 code, d247bac3a REPORT-qfn-prompt-reserve.md +121, 44c04a2f9 REVIEW-RESULT.md
   +162 - the latter two add exactly those files each, per `git show --stat`). 0c4602e87 is an ancestor of
   ec20e9978 (`git merge-base --is-ancestor` rc 0), and ec20e9978 is the tip of saguaro/dev (local and
   remote, per `git for-each-ref --points-at`) - "the dev tip at the run" holds. beca19411 diffstat: three
   files, +137/-6 - engines/qfn/src/program/generate.cpp +71/-6, engines/qfn/include/strata/program/split_rules.hpp
   +32, engines/qfn/tests/program/split_rules_test.cpp +34; serve/ untouched by it. Zero attribution lines
   in the four commit bodies (grep of Co-Authored/Claude/Assisted-by/Generated-with/Signed-off: none).

2. The fix's mechanism, at beca19411 (all line numbers re-read from the extracted committed files):
   - The gate `multi_gpu && pf_borrow && !st.profile.empty()` is generate.cpp:7913; the split_pf_mib = 0
     shape it guards is :5275-5276 (`(o.prefill_chunk > 0 && !pf_borrow) ? ... : 0`); room comes from
     stage_room (:7867, lambda :5336-5348, cudaMemGetInfo free net of holdbacks, return checked
     :5339-5341).
   - The unconditional reads avg/cn_floor/cn_run/k_est at :7917-7920 are side-effect-free:
     Prefill::bytes_needed (wrapper prefill.cpp:2827) -> bytes_needed_impl sets `o.count_only = true`
     (prefill.cpp:2845, comment "the same allocation sequence as `init` (`carve`), counted" :2841) on a
     local Alloc - pure arithmetic, and it grows with the ring via stage_slots = max(ring_slots, STAGE_GRP)
     (prefill.cpp:367) times MAXBLOB (prefill.cpp:2883-2885).
   - Floor check `below_loan_floor(sized.size(), cn_floor, avg)` at :7921 with kFloorChunk = 256 (:7914);
     reserve = prompt_reserve_bytes(cn_run, kPfHeadroom) = bytes_needed(512) + 512 MiB (:7922, constants
     :7915-7916); refuse condition `room - reserve <= 0` at :7926, one stderr line naming the card (st.dev),
     free of total (%.2f of %.2f from cudaMemGetInfo :7924), the 512-token need, the room left, the floor
     shortfall and the remedies, then `return 1` (:7939) - the shape of the other start refusals in the same
     loop (e.g. :7970-7972). `room -= reserve` + `fill_sized(room)` at :7948-7949, so the free VRAM left for
     the prompt path is >= the reserve by construction.
   - The #841 open-retry loop (:7957-7967) only resizes `sized` downward (90% per try, max 3) and never
     touches room or the reserve. The parallel stage fills (threads) start later, :8009-8016, and their
     lambda captures only st/lay/srcp - not sized/used/room.
   - The floor and reservation mirror the codebase's own rules, site by site: below_loan_floor's
     `k <= 0 || k + 128 > slots` (split_rules.hpp:189) matches the fits_one mirrors at generate.cpp:5571,
     5614, 9189, 10105, 14310 and #496's single-GPU min_slots (:7478-7479); the 256 floor is the lend scan's
     bottom (kAutoChunks ends 256, :9183/:10152; explicit scans `c >= 256`, :5590/:9249/:10162); the 512
     reservation is kStepChunks's bottom (:10435, {6144 ... 1024, 512}) with kPfHeadroom = own_fits's
     kHeadroom = 512 MiB (:7916 vs :10440); the priced stage session/device (st.ss at :7918-7919) are the
     ones own_fits (:10449, stages[i-1]->ss for participant i) and init (:10415, st.ss) use for the same
     stage, and st.ss is set by session_init (:6090) before the sizing loop (:7863).
   - Ring ordering (the previous review's LOW finding 1, re-verified): at the sizing loop the ring is still
     the default rule (pinned_ring, prefill.cpp:358, range 356-360); the first set_ring_budget in the file is
     :9182 and decide_split_ring's call is :9696 (lambda :9644, the 96-slot override path :9648-9652 via
     split_ring_slots, engines/qfn/include/strata/program/split_ring.hpp:20), all after the loop; ring_room
     clamps the lend budget at 0 (:10130-10144). So the reservation suffices while the ring at own_fits/init
     time is <= the default read at sizing - true in the below-floor scenario, not provable for every pack
     off-card; the report discloses this and assigns GPU test 1. Confirmed as stated.
   - own_fits now says why it fails when no smaller chunk fits: the new else branch is generate.cpp:10471-10479
     (comment :10472-10473, the line itself :10474-10478); the step-down loop uses separate d2/n2/f2
     (:10461-10465), so the printed figures are the original chunk's first-failing participant's.

3. Feature-OFF behaviour unchanged. With the gate false (single GPU, no pf_borrow, empty profile) the new
   block is skipped entirely. With the gate true but the cache able to lend (below_loan_floor false, :7921),
   only the four pure reads run and the block is skipped. `fill_sized(room)` (:7899) reproduces the original
   inline loop exactly: same body, same `used + b > r` break, and sized/used are freshly declared per stage
   iteration (:7885-7886, inside `for (auto& stp : stages)` at :7863), so the lambda's clear/reset are no-ops
   on the first call. `room` is not used after the gate within the iteration (checked :7950-8060). No new
   locks (nothing lock-like in the changed ranges - the checklist's nested-acquire question does not
   engage), no new threads; every new engine print is fprintf(stderr) at sequential start-up (the file's
   convention), so no stdout interleaving question engages either. OnDevice(on(st.dev)) at :7879 is in scope
   at the cudaMemGetInfo :7924, so the free figure is this card's.

4. Generated file. serve/qfn_engine.py exists, is tracked, and is unchanged in both ec20e9978..HEAD (the
   diff is the report only) and beca19411 (engine-side three files). The brief's extractor paths do not
   exist in this tree - engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py are both absent
   (`ls` fails on both) - and 3b064de7d ("QFN: serve/qfn_engine.py is the source; delete Strata's dead
   server") is in history, exactly as the report states. The generated-file rule is not engaged; the report
   says so correctly.

5. Tests. The plan names no test module, so none was run - correct per this run's rules, and the report says
   so. The new unit block (split_rules_test.cpp:143-176) does exercise the change's off-card logic: the three
   new functions at the edges (loan_slots ceil/-1/non-size; below_loan_floor k<=0, the 128-keep boundary,
   the 100000-slot cache; prompt_reserve_bytes) and the rc1 reproduction's shape - 1.7 GiB at ~1.4 MiB/slot:
   I re-did the arithmetic, ceil(1825361100 / 1468006) = 1244, so the CHECKs at :159-161 (1244 loan slots;
   1371 below the floor; 1372 not) are right. The generate.cpp integration (gate, reservation, refuse line,
   own_fits line) is not unit-tested - by design, it is the manager's GPU batch (tests 1-4 below); the report
   is transparent about that split. My independent compile-only check reproduces the report's: split_rules.hpp
   + split_rules_test.cpp extracted from beca19411 into scratch/review-cpr/, `g++ -std=c++20 -Wall -Wextra
   -I inc -c` -> rc 0, zero warnings (empty log). The binary was compiled and NOT run. The prior run's
   artifacts (scratch/card-prompt-reserve/: the extracted files, empty compile.log, merge-tree.out, the
   built-but-unrun split_rules_test) exist in-worktree as described.

6. Drift and merge due diligence (the second arm's comparison base). dev (saguaro/dev @ ec20e9978) is 237
   commits ahead of 0c4602e87 (`git rev-list --count` = 237); engines/qfn over that range: 79 files,
   +9530/-238 (numstat sum); generate.cpp +797/-25; split_rules.hpp and split_rules_test.cpp unchanged on dev
   (empty diff). The sizing-loop region survives on dev, shifted, exactly as claimed: the original fill loop
   `used + b > room` at dev's generate.cpp:8056, the #841 comment at :8060, floor-rule sites at :5716/:10228.
   `git merge-tree --write-tree ec20e9978 saguaro/q1-qfn-prompt-reserve` -> rc 0, tree
   4b557658dd2196fda3a294232a03c2692128a6af - byte-identical to the prior run's recorded merge-tree.out. The
   merged tree keeps the reservation: generate.cpp carries both qfn-prompt-reserve comments (grep count 2;
   the gate lands at :8078 post-merge) and split_rules.hpp has prompt_reserve_bytes (count 1). The report's
   consequence - that arm 2 must compare against the branch's base build or the branch merged onto current
   dev, never current dev against the unmerged branch - follows from the verified drift and is the right
   call; the choice is the manager's and both options are in the GPU batch.

7. Hygiene. No secrets in the diff (scanned for key/token/password/private-key patterns: the only hits are
   the sense of "token" as prompt chunk). Outside-repo paths appear in the report only as quoted plan text
   (the holder, the harness, BENCHMARKING.md, the agent socket), each explicitly marked as not read under
   this run's rules - disclosure, not access. scratch/ is gitignored (.gitignore:22). The report was
   force-added past the shared info/exclude that names it (line 631, `REPORT-card-prompt-reserve.md`;
   REVIEW-RESULT.md is excluded at line 42, PLAN-*.md/REPORT-*.md at 27-28) - the house way, matching the
   prior commits; PLAN-card-prompt-reserve.md is left uncommitted (excluded at :630), as stated. The cited
   prior results (split_rules_test rc 0, check_hip_compat rc 0, check_pre75 rc 0 over 176 sources, the sm_75
   build rc 0 with the one generate.cpp warning) match the branch's own committed history (d247bac3a's
   report, 44c04a2f9's review); the tools exist in this tree (tools/check_hip_compat.py,
   tools/check_pre75.py) and were not re-run here (not plan-named test modules). The build-warning citation
   checks out: `const double w = (double) bt_windows, ...` is at beca19411's generate.cpp:17091 and at the
   base's :17026 (+65 shift) - a base line, as claimed. The CUDA-name counts check out: 40 cudaMemGetInfo
   and 91 cudaGetLastError uses in beca19411's generate.cpp, the report's "40 and 91 ... confirmed".

## Findings by severity

No HIGH or MEDIUM findings. No correctness bug found in the code under test; the report's every checkable
claim held.

LOW-1 (carried, disclosed - the previous review's nit, re-verified): generate.cpp:7924 ignores the
cudaMemGetInfo return (the `(void) cudaGetLastError()` at :7925 does not help), against the checked pattern
at stage_room (:5339-5341). On a failure the refuse line would print "0.00 GiB free of 0.00" exactly when
the card is sickest. Mitigating context the report does not spell out: the adjacent pre-existing free-figure
print in the same loop (:7881-7884) also ignores the return, so the new code follows its immediate
neighbour's convention; the checked house pattern is stage_room's. Cosmetic; the refusal still fires on the
arithmetic (room - reserve), which does not depend on fb0/tb0.

LOW-2 (observation, mine): the new own_fits diagnostic (generate.cpp:10471-10479 at beca19411) is NOT gated
by the reservation gate - it fires in every mode (including single-GPU, where own_fits checks participant 0
alone, :10442-10453) whenever own_fits fails and no smaller chunk fits, adding one stderr line to a path
that previously stayed silent there before the engine stepped down or died in init_prompt_paths (:10483+).
This does not touch any healthy path (own_fits succeeds -> the else is never reached), so the plan's second
arm (free-card parity) is unaffected, and the report discloses the line as part of the change and assigns it
GPU test 3 - but the report does not say outright that the line is ungated, and the brief's "feature OFF =
byte-identical" checklist item deserves this precise statement: every path the feature engages is
byte-identical when off; this one line is on an already-failing path in all modes. No action required beyond
the manager knowing it; GPU test 3 covers it.

NIT-1 (cosmetic, in the report under review): "the new block :143-177" - the added block is
split_rules_test.cpp:143-176 (34 lines); :177 is the pre-existing `if (failed == 0)` line. The previous
review carried the same off-by-one. No pin depends on it.

Carried and disclosed by the report, not re-litigated here (all confirmed present in the code/commits):
the CUDA0 / above-floor-card residual (open question 1 - the fix reserves the stage caches only; the
residual death now says why via :10474); the reservation being a floor, not a cap (open question 2); the
average-blob pricing of the floor (open question 3); the ring-budget coupling (LOW finding 1 -> GPU test 1);
the comparison-base decision (open question 5 -> GPU batch arm 2); the own_fits line's "that card's expert
cache left no room" wording in the CUDA0-residual case (cosmetic nit).

## GPU tests left to the manager (none run here; per the plan's CARD RULES)

The plan's two arms plus the batch the report under review assembled - restated, unchanged:

1. (Arm 1) The rc1 gate reproduction with the VRAM holder (the w2b/w2c setup, outside this worktree):
   --max-context 1048576, 4x T4 layer split, holder ~70% per card. Expected: the refusal line
   ("refusing to start - the prompt path cannot run on this card: ...", generate.cpp:7927-7938) or a start
   with shrunken stage caches ("reserving the prompt path's own ... MiB", :7941-7947) - never "device
   buffers ... do not fit" at prompt-path init. Watch CUDA0 (the disclosed residual, open question 1). On a
   reserved card, also confirm own_fits(512) passes and init fits with the ring the lend scan actually chose
   (LOW finding 1 / open question 4).
2. (Arm 2) Production's shape unchanged on FREE cards: healthy layer-split rig without the holder - cache
   sizes, solo tok/s and a 32K read equal the comparison build's. Comparison base: the branch's base
   (0c4602e87) build, or the branch merged onto the current dev (merge-tree verified clean above) - NOT the
   current dev build against the unmerged branch (237-commit drift would contaminate the arm). No
   "reserving" line on a free card; the single-GPU and --no-prefill-borrow / SAGUARO_SPLIT_OWN shapes are
   untouched by the gate.
3. The own_fits line (generate.cpp:10474 at beca19411): a run where a stage's own buffers do not fit and no
   smaller chunk fits either - the line should name the card, the need and the free figure. Note LOW-2: it
   fires ungated, so any mode's failing run shows it.
4. The 256-lendable window, if such a rig is at hand (a stage cache that can lend 256 but not 512):
   behaviour must be exactly the old one (the scan picks <= 256, loans hold, the #448 warning) - the case
   the floor-at-256 (not 512) is designed to preserve.
5. The HIP build on a ROCm host (compile-only was checked via tools/check_hip_compat.py at the prior review;
   no ROCm here, and the counts above confirm the changed lines add only pre-existing mapped names).

Card rules as passed on by the report (unverifiable from this worktree): mangonel's cards only via the
int-134 harness's win3.sh (or win4.sh once harness-flock lands) - it holds mangonel's agents, CLAIMs
/tmp/gpu-status, stops llama-swap, clock-locks, ALWAYS restores; check /tmp/gpu-status first and wait if
another CLAIM is there; each window <= 15 min with >= 5 min of production between; stop every server
started. Mortar cards: ssh with the run's agent socket, CLAIM its /tmp/gpu-status, `sudo -n systemctl stop
saguaro` only if active and start it again after, own port 8091+ and paths. Never touch /opt/llm/saguaro or
Paul. Method per docs/BENCHMARKING.md (interleave arms, rotate order). Results to plans/q1/<task>/RESULT.md
(not in git).

## What this run did

- Read-only review; wrote REVIEW-RESULT.md (this file) only. No code edited, no engine built or run, no
  test module run (the plan names none), no GPU binary, no nvidia-smi, nothing outside the worktree read,
  listed or written.
- Verification evidence under scratch/ (gitignored): scratch/review-cpr/ - the four extracted files under
  test (generate.cpp, prefill.cpp, split_rules.hpp, split_rules_test.cpp at beca19411), dev's generate.cpp
  (ec20e9978), the compile log (empty, rc 0) and the compile-only object.
- Committed only REVIEW-RESULT.md, force-added past the shared info/exclude that names it (line 42), the
  house way for the task's review (precedent: 44c04a2f9 on the branch under check, cbf8ee398 on dev). The
  PLAN file stays uncommitted, per house precedent. No attribution lines.