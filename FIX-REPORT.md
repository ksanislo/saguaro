# FIX-REPORT - model-pages-b-142 (the review's fixes)

Review: REVIEW-RESULT.md (FIX-FIRST), of the branch's six commits (five pages plus its report, e0de00da30..
9ca69a883b) against PLAN-model-pages-b-142.md. Every finding is fixed - all seven, none deferred, nothing blocked
(no BLOCKED.md). Each fix is one commit, a documentation edit only: the seven fix commits touch four of the five
pages (ling-3.2-air.md drew no finding) and REPORT-model-pages-b-142.md, and this file; README.md and docs/MODELS.md
stay untouched (plan item 4).

## H1 (High) - fixed: 1ed1c6b07a

Finding: both Qwen pages listed Turbo's expert skipping under "Not supported yet" ("the engine skips no experts,
so the page hides the Skip choice"), against the tree: the QFN engine applies the live per-request Turbo's expert
skip and reports it, and the page offers the Skip choice (serve/server.py:5130-5138,
engines/qfn/src/program/generate.cpp:14344 "INFO turbo_skip=1", engines/qfn/src/core/verify.cpp:2450-2456,
serve/web/turbo.js:146,154,195-197, serve/web/chat-view.js:432-436, docs/SETTINGS.md:562-563; hidden only for a
QFN from before the skip build).

Changed: the bullet rewritten to what the code does, identically on both pages - "Turbo runs on this engine. The
live per-request Turbo (Settings > Turbo, live, or a chat's own bolt) drops or skips experts for speed, and the
engine applies the skip, so the page offers the Skip choice. The Turbo button (Settings > Chat defaults) sets the
model's fastest settings - on this engine the MTP drafter and no skip rows: QFN's expert skipping lives wholly in
the live half." (the button's engine half: serve/models.py:1315-1319, TURBO_DRAFT's "qfn": "mtp" and "QFN has no
expert-skipping environment knobs"). The rewritten bullet moved out of "Not supported yet" into "Thinking and
sampling" (qwen3.8-flash-next.md:85-88, qwen4-35b-a3b.md:89-92): the review said "rewrite the two bullets to what
the code does", and what the code does is support, not a lack - a bullet describing a shipped, visible feature
cannot stay under "Not supported yet". The MODELS.md:466 difference ("no live Turbo (the engine skips no experts)")
is now item 7 of the report's Text vs code list, per plan item 2; MODELS.md itself stays untouched.

## M1 (Medium) - fixed: 1fee04a76a

Finding: docs/models/inkling-2-mini.md:16 said the setup's pick includes "one 16-23 GB AMD card"; the code's floor
is 12 GB (families/ik2.py:74 AMD_MIN_GB = 11.0, "a 12 GB AMD card as the driver reports it"; families/ik2.py:353-367
amd_unsupported wants one RDNA 3 / 3.5 / 4 card of 12 GB or more; saguaro.py:15014-15017 picks Inkling on exactly
one such card under 24 GB where no QFN quant runs - QFN needs 15 GB or more, families/qfn.py:68), so the range is
12-23 GB. The page also contradicted its own intro bullet (12 GB or more).

Changed: inkling-2-mini.md:16 "16-23 GB" -> "12-23 GB". The MODELS.md:54 / SETUP.md:130 / AMD_SAGUARO.md:16
difference (all three say 16-23; AMD_SAGUARO.md's own sentence contradicts it - a 16 GB card with 96 GB of RAM
gets Qwen3.8-Flash-Next) is now item 8 of the report's Text vs code list, per plan item 2; the three documents are
outside this job's scope and stay untouched.

## L1 (Low) - fixed: 3e260e70bd

Finding: docs/models/qwen4-35b-a3b.md:17's "43.6 tokens/s" (one Tesla T4, 70 % of the experts in pinned RAM) is
in neither ref/SPEEDS.md (the 1x-T4 Qwen4 cell is empty) nor ref/BENCHMARKS.md - it is docs/MODELS.md:406's figure
(also docs/SETUP.md:95, CHANGELOG.md:1962), outside the plan's permitted speed sources and undisclosed.

Changed: the figure kept with its machine and named to its source - the bullet now reads "writes 43.6 tokens/s
([MODELS.md](../MODELS.md))" (qwen4-35b-a3b.md:17) - and the report's Sources section discloses that this one
figure is from neither speed file and where it comes from. Why kept rather than dropped: the review offers either
fix; the figure is measured, carries its machine, is the evidence for the "One GPU and RAM is enough" bullet, and
the inline link keeps the neighbour's "All figures: SPEEDS.md" from extending to it.

## L2 (Low) - fixed: 50f284a4c8

Finding: the report's note 6 and open question 3 claimed docs/METAL.md carries no anchors for #qwen4 / #inkling,
so the pages' links do not resolve, and asked whoever owns METAL.md to add them. It already carries them.

Changed: note 6 corrected - docs/METAL.md carries `<a id="qwen4"></a>` (line 27) and `<a id="inkling"></a>`
(line 115; the review's ":158" for inkling is off, its substance holds), so both anchors resolve - and open
question 3 dropped (renumbering the last one). No METAL.md task was owed and the pages needed no change; my
link/anchor check (scratch/linkcheck.py, this run) resolves every relative link and anchor on the five pages.

## N1 (Nit) - fixed: 8b3dc7f634

Finding: docs/models/ernie-5.5-flash.md:12 used the word "new" ("its next turn reads only its new tokens") against
plan item 5's per-word rule, and the report's "No word 'new' ... (checked by grep)" claim overstated (grep -w
finds it).

Changed: the bullet reworded to the review's suggested phrase - "its next turn reads only the tokens it has not
read" (ernie-5.5-flash.md:12-13); grep -w new now finds nothing on any of the five pages. The report's claim made
exact: it now says the ERNIE page's one functional use was reworded after the review. (The pre-existing
glimmer.md:4 / nemochonk.md:3 "It is new in 1.4.0" are not among this job's five pages and stay untouched.)

## N2 (Nit) - fixed: 8c94c86a15

Finding: the report's line-count table counted inconsistently - qwen3.8-flash-next.md as 94 (content lines; the
file has no trailing newline, wc -l says 93) while the other four used wc -l.

Changed: the table now counts all five by wc -l after the review fixes (96 / 103 / 88 / 87 / 88), with a note
saying so and where each page's commit is; the intro's line range updated 87-99 -> 87-103 to match. All inside
the plan's 60-130 either way. The files' missing trailing newlines are left as they are (not owed, and changing
them would touch every page's last byte for nothing).

## N3 (Nit) - fixed: c46bfeb00b

Finding: docs/models/qwen4-35b-a3b.md:30-31 "Every quant is a folder of two files" is imprecise - the page itself
says ggml-org's Q8_0 is in three files (line 56).

Changed: "Every unsloth quant is a folder of two files - the model, and its n-gram table" (qwen4-35b-a3b.md:31-32),
the review's exact wording. The looseness was inherited from docs/MODELS.md:387 ("Each quant is a folder of two
files"; the review cites :389-390, the sentence starts at :387), which stays untouched.

## Checks run (CPU only, inside the worktree)

- Link/anchor check (scratch/linkcheck.py): every relative link and anchor on the five pages resolves - targets,
  heading slugs and `<a id>` tags - including the new [MODELS.md](../MODELS.md) link and both METAL.md anchors.
- grep -w new over the five pages: no match. grep "16-23" over docs/models/: no match.
- wc -l: 96 / 103 / 88 / 87 / 88, all inside 60-130; edited prose lines are inside the pages' ~118-column wrap.
- git diff eaf10bbee8..HEAD --stat: four of the five pages, REPORT-model-pages-b-142.md and this file only;
  README.md and docs/MODELS.md untouched; serve/qfn_engine.py untouched (it is not in the diff and this job
  changes no code).
- The review's own verified list (speeds, files, contexts, licences, D-069) was re-checked only where a fix touched
  it; nothing else was re-opened.

## Tests, GPU, HIP, CUDA

- Test modules: the plan names none, so none were run (per the brief: only the modules the plan names). The change
  is documents only - no code, no build, nothing to exercise.
- GPU: nothing that uses a card was run - no CUDA/HIP test binaries, no engine, no nvidia-smi or rocm-smi load.
- HIP: no changed file has a HIP part - all seven fix commits touch markdown only - so no HIP syntax check was run
  (stated per instructions; no configure, no sweep of the 668 files).
- CUDA: the change touches no source file, so no CUDA target covers anything it changed; nothing was built.

## Card checks owed to the manager

None. A docs-only change has nothing for a card to show: the branch builds and runs nothing, and the manager owes
no GPU test for it.