# REPORT-up1-upstream-intake-14 — the plan's intake, audited item by item against the tree

**Base:** HEAD = ec20e9978 ("Merge Saguaro 1.3.4 back into dev") = the tip of `saguaro/dev`, on branch
`saguaro/q1-up1-upstream-intake-14`. Upstream: remote `origin` = mw00/project-maya, fetched in this repo's object
store (`origin/main` at 0131599a9; the 12-07 survey's range aad6b12c5/v1.1.90..origin/main = 453 commits).

**What this run changed: nothing in the tree.** The plan (Ken, 12-05) lists 26 takes plus the docs/UPSTREAM.md
policy. Every one of them was checked against this tree — by ancestry (`git merge-base --is-ancestor` per port
commit), by reading the landing sites (file:line below), and against the 12-07 survey's classified ledger
(REPORT-up-maya-1207.md, recoverable at 0b342dd8e). Result: **23 items are already in the tree**, **2 are
not-applicable / already-have on different architecture** (#1497, #1466 — detailed below), and the remaining
speed work (Inkling's AMD kernels and the CPU-lane self-tuning) **already exists as reviewed topic branches on
`saguaro/int-135`**, the pending 1.3.5 integration branch that contains this HEAD (142 commits ahead) — duplicating
them onto dev would fight the 1.3.5 merge. The only file this run writes is this report.

No code changed, so no greedy/KL gate, build or speed measurement was owed here; the plan names no test module, so
none was run (the run rule: only plan-named modules, one at a time). What ran was read-only verification: git
reads (ancestry checks, diffs of the upstream commits against our landing sites) and greps of the tree. No GPU of
any kind: no CUDA/HIP test binary, no engine, no nvidia-smi. `serve/qfn_engine.py` untouched (the
generated-file rule is not engaged — nothing was edited).

## 1. The fixes (the plan's first list)

| Plan item | Disposition | Where it lives (verified this run) |
|---|---|---|
| GLM #1335 (stopped read corrupts prior save) | IN | 2e8c27a49 "upstream #1335: a reset drops the snapshot past the reused prefix (a cancelled fresh prompt leaked into the next request)" — src/program/generate.cpp +12; an ancestor of HEAD. The 11-24 PR-eval trail records dev already carrying it ("#1335 is the one PR never apply-checked because dev already carries it", 3b2e6115b) |
| GLM #1475 (stop inside a drafting step keeps state) | IN | c21e0af52 — the shared verify-window commit helper include/maya/core/glm_verify_commit.hpp (exists) + tests/glm_verify_commit_test.cpp (exists, in the CI workflow), wiring in src/core/glm_dflash.cu (decode_dflash) and the pipelined MTP path |
| Same answer on 3+ GPU splits | IN | 793b63ffc, the port of upstream v1.1.94's glm-steady2 (7cb3a7b26): SAGUARO_GLM_WIN_PROV, on by default — src/core/glm_window.cu:1651-1653 (the one getenv), docs/SETTINGS.md:215 (the row) |
| The second `</think>` after a budget | IN | 49fdbb1e2, the port of upstream #1286: SAGUARO_LATE_CLOSE, on by default (the parser, the run loop feeding the second close token on our TOKEN-closing GLM, gated on glm_effort) + upstream's GlmLateClose tests |
| Raw-markup tool calls refused | IN | upstream #1412 via the pr-take-3 merge c5fcf5f39, with the review's FIX-FIRST round 2 in f2b7f59c6 (the jstr arm's held pieces go through the markup check; both IN) |
| #1334 picture prompts reuse | IN | 7ff65c1ea — GLM conversation checkpoints keep the img hash of their prefix's pictures; the four matchers require it (hand port onto our generate.cpp) |
| DeepSeek #1392 (thinking after early close) | IN | a09b64f36 (the engine/serve behaviour) + a37c32aed (the int-133 review's follow: THINK_CLOSED only on DeepSeek's template, the Anthropic stream skipping #1286's late_close) — both IN |
| DeepSeek #1421 (CPU pool one caller at a time) | IN | 803c42a49 "ds4 pool: run() takes one caller at a time (upstream #1421)" |
| Hy4 #1371 (--tp first-dispatch deadlock) | IN, both halves | 78520a49a (hy4_tp.cpp: the Summer helper starting after the first dispatch must not miss gen 1 — the deadlock) + 90f9c1d8d ("the second half: hy4 x16_* into Gpu, kv_load_mu around the parallel layer load"); the upstream PR's test tests/hy4_tp_summer_test.cpp is in the tree, registered at CMakeLists.txt:591-595 and built in .github/workflows/tests.yml:94 (CPU-only) |
| Hy4 #1384 (DFly2 crash on Radeon) | IN | 6daea18a1 "hy4: DFly2 key build no longer traps on AMD (upstream #1384)" |
| Ling #1398 | IN | 46c8ae7fa "Ling: a draft step's staged experts stay inside the staging slots (upstream #1398)" |
| Inkling #1497 (session cache resumed/branched) | ALREADY-HAVE, different architecture — see §3 | the parked-conversation system: src/ik2/ik2_main.cu:16158-16169 (`reach` — "the one it can go on from furthest (its shared start, back to a snapshot unless it is all of the conversation)"), :16203 (`unpark(j, fork ? r_best : -1)`), :14991-14993 (unpark's contract: "its start up to a snapshot at `upto` (it stays kept: the request goes another way from there)"), the --parallel read-back via slot_head_join at :15577-15591 (bl16), Conv::points in src/ik2/ik2_convs.hpp:87; Metal carries the same rule (6c6908be0) |
| Inkling #1397 (small max_tokens) | ALREADY-HAVE (predates the plan) | eb1d2c429 (11-22, before the 12-05 plan): "a tiny max_tokens with thinking on closes Inkling's reasoning with room for the answer, as the other engines' budget does" — serve/server.py:964-965 (THINK_TINY_LIMIT = 1024) and :7500-7509 (the ink_close reserve block, the same quarter/floor/cap rule as the budgeted path). Upstream's own 908a7698a is the same rule arriving independently upstream |
| Inkling #1514 (ROCm BLAS refusal) | IN | 84c316788 "Inkling 2 on AMD: the drafter's fold without BLAS gemv; a refused BLAS call leaves the drafter out instead of ending the start (upstream #1514)" |
| server #1466 (500 on simultaneous first requests) | NOT-APPLICABLE — see §3 | the bug is a race between `_lit_memo` and `_prompt_memo` in upstream's PromptMemo/LiteralMemo memoisation inside `Service.render_ids`; our serve/server.py has no prompt memo at all — render_ids (:4257) computes `mark_literals` statelessly per request, no shared mutable state, no AttributeError reachable. (grep: no `PromptMemo`/`LiteralMemo`/`prompt_memo` anywhere in the tree's Python) |
| server #1306 (engine error blamed on RAM) | IN | 0b319aa0d "upstream #1306: an engine that stops itself with an error ... is no longer reported as a lack of RAM" + serve/test_server.py's test |

## 2. The speed/design list

| Plan item | Disposition | Where it lives |
|---|---|---|
| DS4 #1477 (prompt readers on the GPU's NUMA node) | IN | 7f3b68d83 (upstream d51ccda49): SAGUARO_DS4_READER_PIN, on by default — docs/SETTINGS.md:1031, src/ds4/ds4_reader_pin.hpp + ds4_model.cu; the int134b-nits review fixed its doc row (4e299bcd9) |
| DS4 #1467 (pipelined decode across a layer split) | IN | bl41: 017e6f843 / f00c05935 / 6e584e758 + report 942b1a585, merged cc8b0ba4e; SAGUARO_DS4_PIPE **off by default** (SETTINGS.md:1003) per the plan's measure-first rule; the CPU-side scheduler's test tests/ds4_pipe_sched_test.cpp is ctest-registered (CMakeLists.txt:491-493); the review (70cc2365b) lists the manager's card batch |
| GLM #1443 (fused DFlash2 graph) | IN | bl42: 568f84979 (fused kernels) + f9bde5b75 (the three-part draft_start graph), merged 5bac24931; SAGUARO_GLM_DFLASH_FUSED / _GRAPH on (SETTINGS.md:236-237), CUDA only, HIP compiles the capture off; the review (ad83c6631) lists the card batch (tok/s + acceptance, KL ~0, greedy 256 identical) |
| GLM #1441 (verify window share) | IN | eb06e4dd8 (the lock-free Workers BatchSlot ring, cache-line-padded atomics) + 4810da4d2 (SAGUARO_GLM_WIN_FUSE_COMBINE, on, "bit for bit the same" — SETTINGS.md:227) |
| GLM #1500 (CPU row cost timed on this CPU) | IN | bl44: c6ca56c5c (time_rows at the cal step, include/maya/core/glm_cal.hpp + tests/core/glm_cal_test.cpp) + 053fab878 (the split's first plan from the timed row), merged b4910c8c4; report 053fab878's predecessor 0fbf3cfdc carries the manager's card batch (mangonel, timed vs 0.05 fixed) |
| GLM #1493 (prestage, opt-in) | IN | bl45: 58945dd1a, merged 95b310ac8; SAGUARO_GLM_PRESTAGE_PROP **off by default** (SETTINGS.md:179, "Can shift the resident/CPU split and greedy tokens" — the opt-in the plan asked for); report 10db52ef8 carries the optional card batch |
| Inkling confidence-sized drafting | IN | bl48: merged bc3b4afe5 (step 3 at 1362c14af; src/ik2/ik2_conf_window.hpp in the tree); SAGUARO_IK2_DRAFT_REST / _TRUST / _PFX_WIN, defaults 0/0/0 — the decisions only, the verify path untouched; the review (f991bfbb6) lists the card batch |
| Inkling AMD decode/read gains | ON saguaro/int-135, not dev — see §4 | bl46 (the RDNA own-row kernels: NVFP4/IQ1_S/IQ2_XXS + the drafter's Q8_0, SAGUARO_IK2_RDNA_IQ/_NV) and bl47 (the AMD matrix-core prompt kernels: SAGUARO_IK2_RDNA_PF/_PF_Q/_RG/_AT, HIP-only), integrated on int-135 with the review's fix for bl47's duplicate-hook artifact (e058597d7) and the MERGE-WITH-NITS verdict (e91184597); the dev tree has neither (no RDNA_PF/RDNA_IQ/RDNA_NV/NV symbols, no ik2_rdna_iq/rg/at/pf.inc) |
| Inkling CPU lane self-tuning | ON saguaro/int-135, not dev — see §4 | bl49 (SAGUARO_IK2_LANE_TUNE, on, "the CPU lane's size chosen while it decodes", with the lane-parity cluster — int-135's CHANGELOG line b441d3e88); dev has no LANE_TUNE. (The DS4-side "one CPU lane pool for a split of 3+ GPUs", upstream d772eab0a, is a different item and IS on dev.) |
| Hy4 --tp 2 +3-4 % | IN | bl50: 944e5379a (#1310 hc_fin two passes) / d6a1358ea (#1312 rmsnorm two passes) / bb68c5b36 (#1316 attn_combine staging) in src/hy4/hy4_kernels.cu, merged 01fe29d43; SAGUARO_HY4_HC_SPLIT / _RMS_SPLIT on, 0 = the one-block kernels, "the same bits" (SETTINGS.md rows + docs/HY4-FLASH.md bullet, 37cd12e61); report e6c6e1ed3, review 7fff03664 (MERGE-WITH-NITS) |
| cmake auto-arch | IN | bl51: a86711b12 (upstream 7e6c155ad + da8a1e4be, hand-ported): a plain configure builds for this PC's own GPUs (`native`), CUDAARCHS kept, a GPU-less box gets its own FATAL_ERROR; merged 51f887288; report 4ea86fe72 (configure-time only, no built bits can move, no card batch owed) |
| Vision encoder card choice | IN | bl52: 3d19b5efc (upstream #1050, hand port): `--vision-gpu N` in the five setup writers, VISION_KEEP/vision_keep, the refusal on a card the PC does not have; merged 27c7e96b1; the encoder itself already ran in the engines (DeepSeek's/MiniMax's `--vision-gpu`) |

The plan's skips were confirmed still right, per the 12-07 survey's ledger: **src/qwen4moe** stays skipped (its
engine is under the Project Maya Attribution License 1.0 — IDEA-only, no code crosses; ours is ahead anyway);
**Intel Arc/SYCL** N/A (no Arc hardware); **EXL3** tc upgrades LATER (upstream measured on sm_80+/sm_120; a T4
sm_75 A/B is owed before any default).

## 3. The two judgment calls

**Inkling #1497 — already have, on our architecture.** Upstream's fix (daa55ac72, + f16e5fbb2's checkpoints,
#1396) reworks the host-RAM *session cache* (`struct Stash` / `stash_find` / `stash_take` in ik2_main.cu) so an
entry keeps up to 16 earlier snapshots and a request that leaves a session mid-way restores the latest one at or
before where it leaves, the entry staying cached. That cache is the #1130 feature our tree **deliberately deferred
at the u85 intake** (REPORT-u85-merge 2930f7d3e: "deferred: peer-direct signal ring, session cache, tier order +
mode-A drafting ..."; the peer-direct ring was later taken, the session cache was not — ik2_main.cu carries no
`Stash`/`stash_*`/`IK2_SESSION_CACHE_GB` today). What our tree does carry is the same behaviour, built on the
parked-conversation system instead: the solo path's `reach` picks the conversation a request can go on from
furthest, rewinding to the latest snapshot point at or before the shared start unless the request continues the
whole conversation (ik2_main.cu:16158-16169); a request that leaves a kept conversation mid-way forks it —
`unpark(j, upto)` restores "its start up to a snapshot at `upto` (it stays kept: the request goes another way from
there)" (:14991-14993, called at :16203), and `later_turn` keeps the entry in the cache for the request that goes
on with it; under `--parallel`, bl16's `slot_head_join` read-back (:15577-15591) joins a folder head "at the
latest snapshot place at or before the shared start that leaves a token to run". Metal carries the same rule
(6c6908be0: "a resent prompt that ends inside the history goes back to it - the last 4 recorded forwards ...
restore the convs' histories"). Porting daa55ac72 as written would mean reviving the deferred #1130 stash cache
alongside all of this — two mechanisms for one behaviour. The 12-07 survey grades the same commits LATER on the
same reasoning. **No port; recorded as already-have.** If the owner wants upstream's stash implementation anyway,
that is a new decision (the deferral was deliberate), not a plan item.

**server #1466 — not applicable.** The upstream PR (closed; its fix landed as 743a4c09c) swaps two assignment
lines in `Service.render_ids` so `_prompt_memo` is set before `_lit_memo`, fixing an AttributeError/500 when a
second request renders while the first builds the memos. Our `render_ids` (serve/server.py:4257) has no memos —
it re-renders per request with no shared state — so neither the bug nor its fix has a landing site. The 12-07
survey grades 743a4c09c LATER for the same reason. **No port.**

## 4. The items living on saguaro/int-135

`saguaro/int-135` contains this HEAD and is 142 commits ahead — it is the pending 1.3.5 integration (17 branch
merges, reviewed MERGE-WITH-NITS at e91184597). The plan's "Inkling AMD decode/read gains" (bl46/bl47) and "CPU
lane self-tuning" (bl49) are merged there with their tests and their manager card batches recorded in
REPORT-int-135.md (in history; dropped from the tree at merge per the house rule). They are **not** on dev, and
re-porting them onto dev now would duplicate reviewed code and conflict at the 1.3.5 merge. The plan's own rule —
"Measure each speed item on our hardware before default-on" — is satisfied by the way they ship: RDNA kernels
HIP-only (an NVIDIA build compiles none of it), LANE_TUNE's card A/B on the manager's list, and bl47's
OFF_DYNAMIC+SPLIT regression check first on that list. If the owner wants any of them on dev before 1.3.5, the
move is a merge out of int-135, decided by the manager.

## 5. The docs item

Done, and in the tree since 12-05: docs/UPSTREAM.md:3-6 carries the policy the plan asked for — "Saguaro forks
from upstream Project Maya at 1.4.0. The last wholesale intake was upstream v1.1.90. From now on each upstream
release is triaged (take / port / skip) ... The history stays; the rename layer below retires with the 1.4 naming
pass." — with §5's cadence rewritten per-release (triage within a day or two; open PRs about weekly, resuming
from the last recorded pass) and §2's note that sections 2 and 5 apply to triaged parts, not whole releases.

## 6. Files

- Created: REPORT-up1-upstream-intake-14.md (this file, force-added past the shared info/exclude that names
  REPORT-*.md — the check-ignore output shows the pattern at line 901; the file itself was never read, and the
  gitdir is outside the worktree) and scratch/up1/ (the survey extract and the daa55ac72 diff used for the
  audit; scratch/ is gitignored).
- Changed: no tree file. PLAN-up1-upstream-intake-14.md stays uncommitted (the house rule; the exclude names it
  at line 900 per the same check-ignore output).

## 7. Tests run and their results

None. The plan names no test module, and the run rule allows only plan-named modules; no code changed, so no
build, no greedy/KL gate and no speed measurement was owed at audit time. What ran, all read-only and CPU-only:
per-item `git merge-base --is-ancestor` checks against HEAD (every commit cited IN above), `git show` of the
upstream commits (743a4c09c, daa55ac72, f16e5fbb2, 1ecc6bb4b, 13442e6a7) against our landing sites, and greps of
the tree for the landing symbols (WIN_PROV, THINK_TINY_LIMIT/ink_close, RDNA_PF/RDNA_IQ/RDMA_NV, LANE_TUNE,
stash_*, PromptMemo, load_context_prefix, kStashPts). The modules that verify the cited landings are registered
and CPU-only where they exist (hy4_tp_summer_test at tests.yml:94, ds4_pipe_sched_test and glm_verify_commit_test
and glm_cal_test in ctest) — none was run here because none is plan-named; the manager may run any of them.

## 8. GPU tests left to the manager

Nothing new from this run (nothing built, nothing changed). The standing lists, where each is written:

- bl41 DS4_PIPE: the card batch in its review (70cc2365b) — engagement line, parallel_test.py measure arms 4/8
  chats PIPE=1 vs 0 interleaved, the together greedy check at 256 tokens, the KL floor if greedy differs.
- bl42 GLM DFLASH_FUSED/GRAPH: the review's (ad83c6631) two-load batch — tok/s + acceptance, target-logits KL
  ~0, greedy 256 identical, glm_dflash_test on a card both arms, the real HIP/gfx1201 syntax build, the sm_61
  compile on CUDA 12.x.
- bl44 GLM CPU row timed: report 0fbf3cfdc's batch — mangonel GLM 32K + 65K reads, timed vs 0.05 fixed,
  interleaved x3, clock-locked, greedy 256 + a short KL, the pre-bl44 cal line's re-time-only backward-compat.
- bl45 GLM PRESTAGE_PROP: report 10db52ef8's optional mortar batch — HIP gfx1201 build, PROP 0/1 short-chunk
  reads, the greedy-shift caveat.
- bl48 IK2 confidence drafting: the review's (f991bfbb6) card batch.
- bl50 HY4_HC_SPLIT/_RMS_SPLIT: report e6c6e1ed3's batch — the HIP build + hip_syntax_check, hy4_kernels_test on
  the card, the decode tok/s A/B with the greedy identity, the --kld-save logits bitwise cmp (and the #1316
  third arm the review adds).
- bl52 vision card choice: tools/test_setup_qfn's TheEncodersCard/VisionEntryKeeps are CPU (217 OK at the port);
  the GLM writer's move was checked by reading against tools/test_maya_metal.py's vision-entry test — the
  manager's real-encoder runs stand as listed there.
- int-135's list (for bl46/bl47/bl49 and the rest of 1.3.5): REPORT-int-135.md's per-branch card list, first the
  HIP compile of the merged .inc chain, then bl47's L-b correction batch and the OFF_DYNAMIC+SPLIT regression
  check (e058597d7's witness), then the lane-tune A/B.
- The 3+ GPU-split steady answer (WIN_PROV, on by default): the plan's "same answer on 3+ GPU splits" is a
  correctness item whose on-card witness is the same-answer check across starts on a 3+ card split — cited in
  793b63ffc's trail; no new run owed here.

## 9. Open questions

1. **docs/UPSTREAM.md §7's triage log** still ends at the 2026-11-24 row, although the 12-07 survey pass and
   this audit have both run since (the survey's report was dropped from the tree at merge, and §5 says each pass
   resumes from the last recorded row). Adding a row recording the up-maya-1207 pass and this audit is a one-line
   doc change the owner may want; this run left it alone (the plan's docs item — the policy block — was already
   satisfied, and an unasked doc edit was not made).
2. **#1497**: recorded as already-have on the parked-conversation architecture (§3). If the owner reads the plan
   as wanting upstream's stash-cache implementation regardless of the u85 deferral, that is a new decision — the
   two mechanisms would then coexist, and the port would owe the full greedy/KL gate on the resumed-request path.
3. **int-135's timing** for bl46/bl47/bl49 (§4): the plan's speed items ship with 1.3.5 unless the manager moves
   them out earlier.
4. The plan's per-item deliverable ("branch, test, KL/greedy result, measured speed where relevant") lives in
   each port's own report/review commits (cited per row above; several were dropped from the tree at merge per
   the house rule but are recoverable from history by the cited hashes). This audit adds no new measurement;
   every speed figure in the citations is upstream's on upstream's hardware, as the survey disclosed.