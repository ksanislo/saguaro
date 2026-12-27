MERGE

Second-pass review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (fifteen commits: five pages,
the report, the first review's FIX-FIRST, seven fix commits, FIX-REPORT.md) against PLAN-model-pages-b-142.md,
REPORT-model-pages-b-142.md and FIX-REPORT.md. The first review (eaf10bbee8, FIX-FIRST) raised seven findings
(H1, M1, L1, L2, N1, N2, N3); the coder fixed all seven (1ed1c6b07a, 1fee04a76a, 3e260e70bd, 50f284a4c8,
8b3dc7f634, 8c94c86a15, c46bfeb00b) and recorded each in FIX-REPORT.md. I re-verified every fix against the
tree myself, re-ran my own checks, and re-checked every plan item. Docs-only branch: the diff adds five
markdown pages under docs/models/ and touches three report files - no source file at all - so there is no CUDA
target to build and no changed file has a HIP part; no HIP syntax check was run because nothing needs one
(stated per instructions), and no GPU was run and none is owed (a card run has nothing to show for five
markdown files). The plan names no test modules, so I ran none; my own checks (link/anchor script under
scratch/, greps, wc -l, code cross-checks) stand in for tests and are recorded below.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, so it names no rule ids;
ref/RULES.md binds per the plan - its engine rules (QFN-first, switches, 1M/elastic, bit-identical output) are
for engine work and this branch touches no engine code, and its job rules are met: commit per piece (five page
commits plus the report, then one commit per fix plus FIX-REPORT), REPORT-<job>.md short, no push - the branch
is local only, pushing being the manager's job - and "no card run ... build only the targets your change
touches": the change touches no target, so nothing was built and no card was run).

## Plan conformance

| Item | Status |
|---|---|
| 1. Each page: what the model is (size, active parameters, maker, link), what to know first (machines, pictures/text, speeds in one line with a link), the licence with its notice, the files the setup offers (sizes, default), where the experts live, context, several cards, thinking and sampling, not supported yet, links back; ref/glimmer.md's headings and order, 60-130 lines, plain words | done - e0de00da30, cb5423e57e, 9da482f1d0, 8f9c4fbdeb, 9b0c1a80e1, plus the fix commits: all five pages carry ref/glimmer.md's headings (ref/glimmer.md:18,24,32,49,59,69,79) in its order, with the plan's "Where the experts live" between "The files" and "Context"; each opens with the model (size, active parameters, maker, HF link - e.g. qwen4-35b-a3b.md:3-6), the intro bullets (machines, pictures/text, one speed bullet with its link, the setup's pick - e.g. qwen3.8-flash-next.md:7-19), the licence with its notice, the files table with sizes and the default, and "Back to [the models](../MODELS.md) and the [README](../../README.md)" (:21); wc -l 96 / 103 / 88 / 87 / 88, all inside 60-130. The ERNIE page's speed bullet links ../BENCHMARKS.md rather than ../SPEEDS.md because SPEEDS.md carries no ERNIE column (ref/SPEEDS.md:6's header) - disclosed in the report (:39-41) and correct: the ERNIE rows live in BENCHMARKS.md:41-42 |
| 2. Sources: docs/MODELS.md's section, the model's own document, USING.md, SETUP.md, and the CODE (families/, the setup's menus, download.json); where text and code differ the code is right and the difference is listed in the report | done - the report's Sources section (:33-38) names all of them; the code-is-right differences are now eight items in the report's "Text vs code" list (:47-83), including the two the first review found absent then: item 7 (MODELS.md:466's stale "no live Turbo" vs the QFN skip the tree applies and reports) and item 8 (the 16-23 GB AMD floor in MODELS.md:54 / SETUP.md:130 / AMD_SAGUARO.md:16 vs the code's 12 GB) |
| 3. Speeds only from ref/SPEEDS.md and ref/BENCHMARKS.md, with their machine; no figure of your own, no promise | done - with one disclosed deviation, resolved the way the first review's L1 offered: every speed figure on the five pages checks out against the two files (my list under "What I verified"), except the Qwen4 page's "43.6 tokens/s" (qwen4-35b-a3b.md:16-17), which is docs/MODELS.md:406's figure (also SETUP.md:95, CHANGELOG.md:1962; the 1x-Tesla-T4 Qwen4 cell in SPEEDS.md is empty, ref/SPEEDS.md:10). It is kept with its machine, named to its source on the page (the inline [MODELS.md] link) and disclosed in the report's Sources (:39-43) - measured, sourced, no promise, which is what the item forbids against. No other figure is of the coder's own; no promise anywhere (grep) |
| 4. Engine details (kernels, switches, development notes) do not come over: link the existing document; move or delete no text elsewhere; README.md and docs/MODELS.md untouched | done - the diff's file list is five pages plus the three report files: README.md and docs/MODELS.md untouched (verified by name-only diff), no text moved or deleted elsewhere; the pages link SETTINGS.md, TUNING.md, METAL.md, AMD_SAGUARO.md, WINDOWS.md, P100-TESTING.md, SETUP.md, INKLING2.md, INKLING2-MINI.md, LING.md, ERNIE55.md, SPEEDS.md, BENCHMARKS.md instead of carrying engine details, and name only user-facing flags and ids, as ref/glimmer.md does (glimmer.md:14,65-66,75,84); the one environment name on the pages (SAGUARO_DS4_ERNIE_RX, ernie-5.5-flash.md:54) is the user's opt-in for the AMD side card, documented in ERNIE55.md, not a kernel or development note |
| 5. No word "new", no version history on the pages | done - grep -w new over all five pages: no match (the ERNIE page's one functional use was reworded, ernie-5.5-flash.md:12-13, and the report's claim made exact, REPORT:28-29); no version-history pattern (grep for v N.N / version N / N.N.N: no match on any page) |
| 6. Finish with REPORT-model-pages-b-142.md | done - 9ca69a883b, updated by the fix commits and completed by FIX-REPORT.md (c06e6e330a), which records each finding's fix with its commit and re-verified code references |

## The first review's seven findings: all fixed, each verified by me

- H1 (High) - fixed, 1ed1c6b07a. Both Qwen pages' Turbo bullets now say what the tree does: the live
  per-request Turbo's expert skip runs on QFN and the page offers the Skip choice; the Turbo button sets the
  MTP drafter and no skip rows (qwen3.8-flash-next.md:85-88, qwen4-35b-a3b.md:89-92, moved out of "Not
  supported yet"). Verified against the code: serve/server.py:5130-5138 (turbo_skip_supported - "The engines do
  (GLM, DeepSeek, MiniMax by their SeqTurbo bars, QFN since its s1 residency-table skip) ... only a QFN started
  from an older build ... answers false and the page hides the Skip choice"),
  engines/qfn/src/program/generate.cpp:14344 ("INFO turbo_skip=1", with the comment naming server.py's
  turbo_skip_supported), engines/qfn/src/core/verify.cpp:2453 (TurboRoute carries the skip rows),
  serve/models.py:1315 (TURBO_DRAFT's "qfn": "mtp") and :1318-1319 ("QFN has no expert-skipping environment
  knobs: its lossy speed lives wholly in that live half" - the bullets' last clause), serve/web/turbo.js:154
  (the Skip choice shown by default, hidden only when the server says false), :186 (the "Turbo, live" heading
  the bullet names) and :188 ("the bolt in its message box"), serve/web/settings.js:25,247-248 (the Turbo
  button under "Chat defaults", with TurboLive beneath it), serve/web/chat-view.js:426,448 (a chat's own bolt),
  docs/SETTINGS.md:534,539,552,562-563 (the same description). The stale claim survives only in
  docs/MODELS.md:466, untouched per plan item 4, and is now report item 7.
- M1 (Medium) - fixed, 1fee04a76a. inkling-2-mini.md:16 now reads "one 12-23 GB AMD card", matching the code's
  floor and the page's own intro bullet (:11-12, "12 GB or more"). Verified: families/ik2.py:74
  (AMD_MIN_GB = 11.0, "a 12 GB AMD card as the driver reports it"), families/ik2.py:353-367 (amd_unsupported:
  one RDNA 3 / 3.5 / 4 card of 12 GB or more), saguaro.py:15007-15017 (the pick: cards all under 24 GB, on hip
  exactly one such card where no QFN quant runs), families/qfn.py:68 (MIN_VRAM_GB = 15.0). The MODELS.md:54 /
  SETUP.md:130 / AMD_SAGUARO.md:16 difference is now report item 8.
- L1 (Low) - fixed, 3e260e70bd. qwen4-35b-a3b.md:16-17 keeps the 43.6 figure with its machine and names its
  source on the page ([MODELS.md](../MODELS.md)); the report's Sources section discloses it and where it comes
  from (:39-43). Verified: docs/MODELS.md:406 carries the figure with its machine; ref/SPEEDS.md:10's 1x-Tesla-T4
  Qwen4 cell is empty; ref/BENCHMARKS.md carries no such figure. This is the fix the first review's L1 offered
  ("drop the figure, or keep it and name its source ... in the page or the report") - both, in fact.
- L2 (Low) - fixed, 50f284a4c8. The report's note 6 now says docs/METAL.md carries both
  anchor tags and they resolve (:65-68); the old open question 3 is dropped and the last renumbered
  (:101-106). Verified: docs/METAL.md:27 `<a id="qwen4"></a>` and docs/METAL.md:115 `<a id="inkling"></a>` -
  note the first review's ":158" for the inkling anchor was itself off; FIX-REPORT's correction to :115 is
  right. My link/anchor script (scratch/linkcheck.py, re-run this pass) resolves every relative link and anchor
  on the five pages, both METAL.md anchors included.
- N1 (Nit) - fixed, 8b3dc7f634. ernie-5.5-flash.md:12-13 now reads "its next turn reads only the tokens it has
  not read"; grep -w new finds nothing on any of the five pages (re-run this pass).
- N2 (Nit) - fixed, 8c94c86a15. The report's table counts all five pages by wc -l after the fixes
  (96 / 103 / 88 / 87 / 88, REPORT:15-23) with a note saying how the first report counted; my wc -l this pass
  matches every number, and the intro's range (:9-10, "87-103") agrees.
- N3 (Nit) - fixed, c46bfeb00b. qwen4-35b-a3b.md:31-32 now reads "Every unsloth quant is a folder of two
  files"; verified against tools/qwen4/models.json:360-369 (Q8_0 is ggml-org's, split 00001-of-00003 - the
  page's own :56 says so) and docs/MODELS.md:387 (the inherited looseness, untouched; FIX-REPORT's note that
  the sentence starts at :387 rather than the first review's :389-390 is right).

No open findings remain: no correctness bug on any page, no plan item left undone, no report claim that
overstates. The report's three open questions (:101-106 - ERNIE's files when they get pinned, MODELS.md's stale
at-a-glance Inkling sizes, the Inkling two-T4 layout name) are correctly scoped out of this job and belong to
model-pages-link-142 or a docs fix; none is a finding against this branch.

## What I verified in this pass (beyond the fixes)

- Speeds, every figure on the five pages against ref/SPEEDS.md / ref/BENCHMARKS.md with their machines:
  Qwen3.8 - 4x T4 45.4/953 (SPEEDS.md:8), 37.3/61.1/95.0 for one/two/four chats (SPEEDS.md:50-51), RX 9070 XT
  ~40/524 (SPEEDS.md:11), P40 17.8/411 IQ3_S (SPEEDS.md:12), M2 Max 10.5/169 IQ3_S (SPEEDS.md:15); Qwen4 -
  2x T4 86-94/1535-1635 (SPEEDS.md:9), RX 9070 XT 108.6/4438 (SPEEDS.md:11), P40 84.0/917 (SPEEDS.md:12),
  2x P40 87.0/1409 (SPEEDS.md:13), M2 Max 62.0/635 and 17.2/317 (SPEEDS.md:15); Inkling - 1x T4 ~40/~840
  (SPEEDS.md:10), 2x T4 72.3/1456 (SPEEDS.md:9), RX 9070 XT ~71/~1670 (SPEEDS.md:11), M2 Max 35.9/442
  (SPEEDS.md:15); Ling - 4x T4 32.0 at 131072 with 25.2 drafting off (SPEEDS.md:8), RX 9070 XT 37.5/1806 at 32K
  with the 2K read (SPEEDS.md:11); ERNIE - P40 11.5 writing and prompts 76/63 at 2K/8K (BENCHMARKS.md:42, the
  2K/8K qualifier from ERNIE55.md:167), the 2x P40 split 12.9 with reads unchanged and decode 12-17 % over the
  x8 card (BENCHMARKS.md:41), "about nine times the experts in VRAM" (BENCHMARKS.md:41: 5,422 against ~600).
  The report's claim that ref/ and docs/ carry identical copies "for these five models' cells" (:38-39) is
  accurate: the only differences between ref/SPEEDS.md and docs/SPEEDS.md are the Glimmer/NemoChonk columns,
  and between ref/BENCHMARKS.md and docs/BENCHMARKS.md one note line about those two - neither touches the
  five models' cells.
- Files, sizes, defaults, ids against the code and manifests: Qwen3.8 - 111.3 / 188.2 / 83.6 / 58.4 / 112.5 GB
  (tools/qfn/download.json's quants, summed over their sha256-pinned file sizes), vision tower 0.9 GB and
  Lamina MTP 0.8 GB (download.json's vision and mtp entries), default ud-q4_k_xl (tools/maya_quants.py:260-261,
  "the model's name alone is UD-Q4_K_XL, the default"); Qwen4 - the ladder's card tiers 8 / 12 / 16 / 20 / 24 /
  32 GB plus Q8_0 for all, and the default (tools/qwen4/models.json's ladder and default_quant ud-q4_k_xl),
  table sizes 11.5 / 15.4 / 21.8 GB (MODELS.md:387-388), the context rule and its "1M on one T4 with 64 GB of
  RAM" example and the K/V figures 0.3 / 2.6 / 10.3 GB (MODELS.md:451-456); Inkling - Strata 19.3 / 14.3 /
  10.5 GB (tools/ik2/download.json:87,97,107: 19,346,685,952 / 14,348,316,672 / 10,471,526,400 B), "about 6
  GiB of RAM ... RAM and VRAM together about 24 GB ... the setup refuses less" (docs/INKLING2-MINI.md:19), the
  context tiers (INKLING2-MINI.md:26-28); ERNIE - 65 / 81 / 127 GB (saguaro.py:290's ERNIE_MEMORY_GB), the ids
  ernie-maya-xs / ernie-s / ernie-m resolve (tools/maya_quants.py:223,483), the files unpinned
  (tools/ds4/download_ernie55.json: every quant's "files" is an empty dict; the manifest's own note and
  saguaro.py:11400-11406 give the --model-dir instruction the page quotes, ernie-5.5-flash.md:17-19), the
  context recommendation rule (saguaro.py:11467-11479 - the page states the rule at :39-40 and :61-62, "the
  largest that fits, else the smallest" included).
- D-069 (no decision by a card's product name): clean. The branch adds no code and no decision. The code's
  pick and support gates key on what the card reports - memory and generation (saguaro.py:15007-15017's vram_gb
  gates; families/ik2.py:69's AMD_ARCHS gfx11/gfx12, :74's AMD_MIN_GB, :394's MIN_CC, :510's arch-plus-memory
  check; families/qfn.py:178's compute-capability gate) - with product names appearing in comments or as
  examples of a capability class; the pages describe those decisions the same way (qwen3.8-flash-next.md:9-19,
  inkling-2-mini.md:10-18, ling-3.2-air.md:10-18, ernie-5.5-flash.md:8-11), naming products only as examples or
  as where a figure was measured. No new product-name decision anywhere on the branch.
- Structure and hygiene: headings and order match ref/glimmer.md plus the plan's experts section on all five;
  every relative link and anchor resolves (scratch/linkcheck.py, re-run); no absolute path outside the repo and
  no secret on any page or anywhere in the diff (grep over the pages and over the diff's added lines - the only
  hits are the reports' own words about the check); no version history; README.md and docs/MODELS.md untouched;
  serve/qfn_engine.py not in the diff; no Co-Authored-By / Claude-Session / Assisted-by trailers on any of the
  fifteen commits (git log --format over the range: zero); the branch is local only (git branch -r --contains
  HEAD is empty) - pushing being the manager's job, never a finding per the brief.
- One observation, not a finding: all five pages lack a trailing newline, consistently; FIX-REPORT discloses
  the choice ("not owed, and changing them would touch every page's last byte for nothing"). Markdown renders
  the same either way; no action owed.

## Checks the brief names that do not apply to this branch

- Behaviour with the feature OFF unchanged (byte-identical paths), locks and nested acquire, threads, stdout
  line interleaving: no code changed, nothing to check.
- A generated file (serve/qfn_engine.py) changed only via its source + generator: not in the diff (and per the
  standing note its generator is gone since 12-05, direct edits would be correct - it did not change).
- Tests that really exercise the change: the plan names no test modules and the change is documents only; the
  report says so (:87) and I concur. My verification above stands in for it.
- A test changed from "answered" to "refused/fails", or any weakened assertion: no test was touched.
- Paths outside the repo, secrets: none (the greps above).

## GPU / HIP / CUDA

- No source file changed: no CUDA target covers anything this branch touched, so nothing was built (no
  nvcc, no -DCMAKE_CUDA_COMPILER run), and no changed file has a HIP part, so no HIP syntax check was run -
  there is nothing to compile (stated per instructions; no configure with tools/hip_syntax_check.py, no sweep
  of the 668 files). The five pages are markdown; the FIX-REPORT says the same for the seven fix commits and I
  verified the diff's file list.
- No GPU was run: no CUDA/HIP test binary, no engine, no nvidia-smi or rocm-smi load.
- Card checks owed to the manager: none. A docs-only change has nothing for a card to show; the coder's report
  (:93-97) says the same and I concur. There is no list of GPU tests to hand over because there are none.

## Verdict

MERGE - all seven first-review findings are fixed and each fix verified against the tree (file:line above);
every plan item is done, item 3 with the one disclosed deviation the first review's own L1 fix sanctioned; no
new finding at any severity; nothing blocked, so no BLOCKED.md is written. The branch's open items (ERNIE's
unpinned files, MODELS.md's stale sizes and Turbo line, the Inkling two-T4 layout name) are disclosed in the
report and correctly out of this job's scope. Pushing is the manager's job; the commits on this local branch
are the branch's done state.