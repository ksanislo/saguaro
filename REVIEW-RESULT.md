VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md: changelog2-144 reviewed against its plan and report

Reviewed `git diff c648f3bfb1a46a50d4fad897cba625451446279a..HEAD` (cf05508ddc CHANGELOG.md, d85f3ac676
REPORT-changelog2-144.md - `git diff --stat` shows those two files and nothing else) against
PLAN-changelog2-144.md and REPORT-changelog2-144.md. Docs only: the 1.4.4 draft section regrouped under the
plan's six headings and brought up to the base. Every check below was re-run here first-hand, not taken on the
report's word.

## What was checked, and how

- **Correctness of every new claim.** Each new or moved item was traced to its stated source: the six family
  switches and their defaults (`SAGUARO_IK2_HOST`...`SAGUARO_MM3_HOST` at serve/families/ik2.py:23-24,
  ling.py:25-26, ds4.py:22-23, glm.py:22-23, hy4.py:23-24, mm3.py:21-22; `DEFAULT_HOST`/`HOST_DEFAULT = False`
  in all six); "unset or 0 starts the old engine" and "translated or refused by name, never dropped in silence"
  (serve/families/host_port.py:32-35 `switch()`, :152-168 `wanted()`, :170-187 `served()`, docstring :1-22);
  "the setup builds that host for these two" (saguaro.py:3353 `HOST_PAIRED = {IK2_TARGET, LING_TARGET}`, the
  quoted "rest are ported but not proven on a card" comment at :3351-3352); "a plain line says so and names the
  way back" (`served()`'s ValueError + the `WAY_BACK` constant in all six family files); per-family state
  (IK2-ON-HOST.md:21,23,84-87,126,139; LING-ON-HOST.md:90,95-96; DS4-ON-HOST.md:9-10,127,132 +
  serve/families/ds4.py:10-12; GLM-ON-HOST.md:7-8,49,162; HY4-ON-HOST.md:57,94; MM3-ON-HOST.md:23,63,82,114).
- **Every figure.** All traced to `docs/design/*-ON-HOST.md` or a commit message, per the plan: 15.8/9.5 GiB
  (c6d01f04c4 subject); 5-10 % / T4 level (0aaaa1fb6e subject); Ling 38-41 vs 37-40 and 17 vs 8.4
  (LING-ON-HOST.md:137,143); MiniMax 5.8-5.9 vs 4.4-4.7 and 32 vs 35 s, two Tesla T4s (MM3-ON-HOST.md:276,280,282);
  Inkling 40-44 vs 42-43 and 70 vs 72 (IK2-ON-HOST.md:319,321); 20.7 vs 17.1 (5e1bfc3c9f subject +
  IK2-ON-HOST.md:126); #57's products and "compute 6.1 with 30 SMs" (63be0849cf subject+body,
  docs/SETTINGS.md:3041); #58's 4 s / 500K tokens (73a17226bb body). No figure without a source.
- **PRs #57-#61.** #58 = 73a17226bb, author StrikeDeader (cfefb5e5c5's join note; `git show -s --format='%an'`);
  #59/#60/#61 = Bg983HjPD992's sm61_hc_fp32_rows/sm61_batch_gdn/sm61_batch_attn (8b017ee695's mapping note);
  #57 = 63be0849cf + 47d4eb8729, author Bg983HjPD992. The Pascal block's lead credits Bg983HjPD992 and says "all
  off by default" (CHANGELOG.md:42-43); #58 is credited at CHANGELOG.md:124. `sm61_prompt_mmq`'s default is
  `false` at docs/SETTINGS.md:3041. #58's diff adds no switch (0 `SAGUARO_` lines among its added lines -
  re-checked here), so "off by default" has nothing to attach to; the coder flagged this (REPORT:149-150) and
  the handling is right - a switchless fix cannot be "off by default", and writing it would be a false note.
- **Pre-existing items kept.** The base section's 23 bullets + 2 lead paragraphs (the report's "25") were
  extracted from c648f3bfb1 and phrase-grepped against the new section: 25/25 present, the two splits (Mac
  picture-refusal clause to For Macs, HIP `--gpus 0` clause to For AMD) carrying their clauses whole
  (CHANGELOG.md:155, :147). The 1.4.3-rc1 section and older are untouched - both diff hunks sit inside 1.4.4
  (old lines 14-55 and 64-93), the rc1 heading stands at CHANGELOG.md:161.
- **Grouping and plan shape.** All six headings present: New (:19), Faster (:72), Fixed (:91), For AMD (:140),
  For Macs (:149), For contributors (:157). The section runs lines 14-159 as the report says; the commit's
  99 insertions / 30 deletions match `git show --stat`.
- **Coverage of the range.** `git log --first-parent v1.4.3..HEAD` = 382 now (380 at the report's HEAD, before
  this job's two commits); `2407dd0bc1..HEAD` = 106 all-commits now (104 then), 23 first-parent code commits
  then. I walked all 23: 14 are in the report's covered list, 8 in its left-out list or its review/report/state
  bucket, and 1 (8b313202c6) is in neither - nit N1 below. No user-facing content of the 23 is absent from the
  notes: 8b313202c6's join feature is carried by the Inkling items (CHANGELOG.md:29-30, :87-89) via 5e1bfc3c9f
  and IK2-ON-HOST.md:126. The left-out judgments (Qwen4-on-Metal unreachable - serve/qfn_host.py:111-112
  returns False on darwin/metal, re-checked; the restore-points completion of an already-announced switch; a
  load-time log line; internal planning fixes; an off, unmeasured batch switch; internal host behaviour) are
  each reasonable and each is given with a reason, as the plan requires.
- **"Off by default unless serve/families/<fam>.py says otherwise".** All six family files say False (above),
  so the changelog's "all off by default" for the six families is exact (CHANGELOG.md:21).
- **No machine named.** No hostname or machine name anywhere in the section; card names (Tesla P40/T4, RX 9070
  XT) appear only as measurement subjects, as the pre-existing items already do. The two GitHub names are the
  credits the plan requires.
- **D-069.** Clean: no code changed, so no new decision of any kind. The changelog's "Decided per card (compute
  6.1 with 30 SMs)" (CHANGELOG.md:47) describes the existing setting's rule as recorded in docs/SETTINGS.md:3041
  and 63be0849cf's body - compute capability and SM count read from the card, not a product name.
- **No secrets, no paths outside the repo.** Grep over the diff's added lines: the only path-like string is the
  repo-relative `tools/hip_syntax_check.py` (CHANGELOG.md:159); no URLs, credentials or absolute paths.
- **Generated file.** serve/qfn_engine.py is not in the diff (the rule is vacuous here); no code, no test, no
  other doc is.
- **Locks / threads / stdout interleaving / feature-OFF-unchanged.** Vacuous: the diff changes no code path, so
  there is no OFF behaviour to keep byte-identical and no lock or thread touched.

## Plan conformance

| # | The plan requires | Status |
|---|---|---|
| 1 | Read `git log --first-parent v1.4.3..HEAD` and the 1.4.4 section; add to the notes what users have not yet been told | done (cf05508ddc; 380 first-parent commits scanned at the report's HEAD, re-counted here: 382 now incl. this job's two; the 23 first-parent code commits since 2407dd0bc1 each accounted for, nit N1 on one hash) |
| 2 | Plain words, one or two lines an item | done (INFO: the six-family item is a lead plus six one-to-two-line sub-items - the plan's own "which, what they do now" for six engines cannot fit two lines; each sub-item is one to two lines) |
| 3 | Grouped New / Faster / Fixed / For AMD / For Macs / For contributors | done (CHANGELOG.md:19,72,91,140,149,157) |
| 4 | Engines on the model host behind their switches (which, what they do now; "off by default" unless the family file says otherwise) | done (CHANGELOG.md:21-37; six SWITCH names and six False defaults verified in serve/families/*.py; HOST_PAIRED saguaro.py:3353; wanted()/served() host_port.py:152,170; per-family state traced to the six ON-HOST docs) |
| 5 | Qwen's next turn no longer re-reads the last answer | done (CHANGELOG.md:109-111; c648f3bfb1's message, near-verbatim) |
| 6 | Ling's pictures work and keep their positions | done (CHANGELOG.md:38-40; ac655ea614; LING-ON-HOST.md unit 5, :95-96) |
| 7 | Inkling's expert cache fills the card | done (CHANGELOG.md:74-76; c6d01f04c4, figures 15.8/9.5 GiB from its subject) |
| 8 | Ling's --ram-cap-gib | done (CHANGELOG.md:142-146; 0ae9d82349/27810a3a7d; the question's shape re-checked at saguaro.py:17743-17747 - asked when the model does not fit the cards and it is no APU, so the item's "on an AMD card" as the case, not the only case, is right) |
| 9 | The pictures' start fault fixed | done (the pre-existing "Inkling with pictures starts again" item, CHANGELOG.md:95-96, from 2407dd0bc1 - the plan's item is this one; no newer picture-start fault exists in the 23, walked above) |
| 10 | PRs #57-#61 with their authors credited by GitHub name and "off by default" | done (#57+#59+#60+#61: Bg983HjPD992 credited, "all off by default" CHANGELOG.md:42-43, sm61_prompt_mmq false at SETTINGS.md:3041; #58: StrikeDeader credited CHANGELOG.md:124, no switch in its diff so the phrase has nothing to attach to - flagged by the coder, REPORT:149-150, handling agreed) |
| 11 | No figures that are not in docs/design/*-ON-HOST.md or a commit message | done (every new figure traced, list above) |
| 12 | Nothing about our own machines by name | done (no machine name in the section) |
| 13 | REPORT lists the commits left out and why | done (REPORT:105-133; nit N1: one covered-range hash absent from both lists, its content in the notes, nothing owed) |

No plan item is absent, and the plan names no PLAN-UPDATE or RCA. Nothing was left for the coder to do.

## Findings

FIX-FIRST grounds: none.

NITs (report bookkeeping only; the CHANGELOG itself needs no change):

- N1 REPORT:108-109's "Covered above" list and REPORT:110-131's left-out list between them omit 8b313202c6
  ("Inkling: several chats' joined step with the experts in RAM (SAGUARO_IK2_HOST_JOIN, off)"). Its
  user-facing content is in the notes (CHANGELOG.md:29-30 and :87-89, carried by 5e1bfc3c9f and
  IK2-ON-HOST.md:126), so nothing is owed to the changelog - the report's accounting just has the gap. A
  one-line addition to the covered list would close it.
- N2 REPORT:29 tags "the pack's own vision tower" with 5c1ac0ef3c, but at 5c1ac0ef3c DS4's pictures were still
  an open, refused unit (that commit's own serve/families/ds4.py header: "the pictures ... are refused by name
  until their units land"; DS4-ON-HOST.md:131 lists unit 6 as open). The state the changelog carries
  (CHANGELOG.md:32-33) is true and sourced at the base - DS4-ON-HOST.md:132 ("Pictures: done on the host
  branch ... the tower standing or falling with the pack") and serve/families/ds4.py:11-12's header, both as
  of c648f3bfb1 (the ds4-pictures-144 merge). I verified the claim itself against those; only the report's
  commit tag is off.
- N3 REPORT:107-108's "104 commits, 23 of them code" mixes two counts: 104 is the all-commits figure for
  `2407dd0bc1..HEAD` at the report's HEAD (106 now), 23 is the first-parent code-commit count. Both numbers are
  correct; the sentence reads as if both were first-parent.

INFO:

- I1 The six-family New item runs longer than the plan's "one or two lines an item" (CHANGELOG.md:21-37), but
  it is one lead item plus six one-to-two-line sub-items, and the plan's own required content (which engines,
  what each does now) cannot fit two lines across six families. Reasonable structure; no action.
- I2 ref/RULES.md:14 (added 12-28) says REPORT-/REVIEW-RESULT-/FIX-REPORT-/PLAN- files are never committed into
  the branch's tree. The coder committed REPORT-changelog2-144.md with `-f` (d85f3ac676), citing the branch's
  established practice and a "known, manager-routed conflict" (REPORT:4-7); REVIEW-RESULT.md sits in the shared
  git dir's exclude too. This review follows the same practice - the harness brief names REVIEW-RESULT.md the
  deliverable and requires it committed - so the tension is unchanged and flagged here for the manager rather
  than resolved on the branch's authority.
- I3 The report's five open questions (REPORT:135-150) are all judgment calls for the manager, none a defect of
  this branch: the SETTINGS.md rows for the six family switches (a docs unit of its own), the released 1.4.3-rc1
  section's pre-rc1 host gaps (left untouched, as the plan scopes this job to the 1.4.4 section), Qwen4-on-Metal
  (built but unrouted - the plan's family-file rule keeps it out), MiniMax's HOST_PAIRED status (follows
  saguaro.py), and #58's switchless note (above).

## HIP and CUDA

None owed, and why: the diff changes no code file - CHANGELOG.md and REPORT-changelog2-144.md are the whole
diff (`git diff --stat`). No `.cu`/`.cpp`/`.hpp`/`.inc` changed, so no `compile_commands.json` entry applies and
there is no HIP part to syntax-check; no CUDA target changed, so there is nothing to build. This is stated, not
deferred - there is no such code on this branch. The 668-file sweep belongs to the integration as always. I ran
no GPU command of any kind: no nvcc/hipcc (nothing to compile), no test binary, no engine, no nvidia-smi/rocm-smi.

## Tests

The plan names no test module and the change is documentation only, so none were run here or by the coder. The
verification a changelog carries is content tracing, and every trace above was re-run first-hand (phrase grep
25/25, figure sources, switch defaults, PR mapping and authors, the #58 no-switch check, the range walk). No
test was changed, so none was weakened.

## GPU tests left to the manager

None owed by this change (documentation only). The card tests for the features the section announces are the
ones already written in the six `docs/design/*-ON-HOST.md` files and their unit reports; nothing here changes
what a card run must show, and the report says so (REPORT:98-103).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md not in this worktree - no plans/ dir, verified this
pass; a docs-only CHANGELOG change touches no SPEC rule's behaviour, no numerics, no kernel, no engine surface,
no spec.lock). D-069 checked and clean (no code, no product-name decision).

## Process notes

REVIEW-RESULT.md is the only file written; committed by named path (`git add -f`, past the shared exclude, the
branch's way for this file - INFO I2). No code edited, nothing else committed. No GPU of any kind. No path
outside the worktree read, listed or written; relative paths only; no cd, no git stash, no pkill -f/pgrep -f;
this review's extracts under scratch/ (base_changelog.md, base_144.txt, new_144.txt). tools/review_lint.py run
on this file before committing. No sub-agents; no questions asked; nothing pushed (the manager pushes).