FIX-FIRST

Review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (six commits, all additions: five new
pages under docs/models/ plus REPORT-model-pages-b-142.md) against PLAN-model-pages-b-142.md and
REPORT-model-pages-b-142.md. Docs-only branch: no source file is touched, so there is no CUDA target to
build and no changed file has a HIP part - no HIP syntax check was run because nothing needs one (stated
per instructions); no GPU was run and none is owed. The plan names no test modules, so I ran none; my own
checks (link/anchor resolution by script, heading order, line counts, "new"/version-history grep,
absolute-path/secret grep) are recorded below and under scratch/. Every finding carries file:line.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified by find;
ref/RULES.md binds but its card-run / CUDA / HIP / switch rules are for engine work - this branch touches
no engine code, builds nothing and runs no card; its "commit per piece, REPORT-<job>.md short, no push"
rules are met: six commits, one per page plus the report, nothing pushed - pushing being the manager's job).

## Plan conformance

| Item | Status |
|---|---|
| 1. Each page: what the model is (size, active parameters, maker, link), what to know first (machines, pictures/text, one speed line with a link), the licence with its notice, the files the setup offers (sizes, default), where the experts live, context, several cards, thinking and sampling, not supported yet, links back; glimmer.md's headings and order, 60-130 lines, plain words | done - e0de00da30, cb5423e57e, 9da482f1d0, 8f9c4fbdeb, 9b0c1a80e1: all five pages carry ref/glimmer.md's headings in its order plus the plan's "Where the experts live" between "The files" and "Context"; the intro bullets (machines, pictures/text, one speed line, the setup's pick) and "Back to [the models](../MODELS.md) and the [README](../../README.md)" are there; 88-100 content lines each, inside 60-130. The ERNIE page links ../BENCHMARKS.md for its speed line instead of ../SPEEDS.md because ERNIE has no SPEEDS.md column - disclosed in the report, and correct. Two of the "Not supported yet" bullets are factually wrong: finding H1 |
| 2. Sources: docs/MODELS.md's section, the model's own document, USING.md, SETUP.md, and the CODE (families/, the setup's menus, download.json); where text and code differ the code is right and the difference is listed in the report | not done - the pages were sourced broadly from the code (most of it verified, below), but two text claims differ from the code and the report lists neither: H1 (both Qwen pages' Turbo bullets vs serve/server.py:5130-5138, engines/qfn/src/program/generate.cpp:14344, serve/web/turbo.js:146-196) and M1 (Inkling's "16-23 GB AMD" pick vs families/ik2.py:74,353-367's 12 GB floor); L1's speed figure is also outside the plan's permitted speed sources and unlisted |
| 3. Speeds only from ref/SPEEDS.md and ref/BENCHMARKS.md, with their machine; no figure of your own, no promise | not fully done - every other speed figure on the five pages checks out against the two files (listed under "What I verified"); docs/models/qwen4-35b-a3b.md:17's "43.6 tokens/s" is in neither file (it is docs/MODELS.md:406 / docs/SETUP.md:95 / CHANGELOG.md:1962's figure, with its machine) - finding L1 |
| 4. Engine details (kernels, switches, development notes) do not come over: link the existing document; move or delete no text elsewhere; README.md and docs/MODELS.md untouched | done - the diff adds six files and changes nothing else (README.md and docs/MODELS.md verified untouched); the pages link SETTINGS.md, TUNING.md, METAL.md, AMD_SAGUARO.md, WINDOWS.md, P100-TESTING.md, SETUP.md, INKLING2.md, INKLING2-MINI.md, LING.md, ERNIE55.md, SPEEDS.md, BENCHMARKS.md instead, and name only user-facing flags/ids as ref/glimmer.md does |
| 5. No word "new", no version history on the pages | not fully done - no version history anywhere (grep); one "new": docs/models/ernie-5.5-flash.md:12 "its next turn reads only its new tokens". It is a functional use, not the "It is new in 1.4.0" pattern the rule targets (compare ref/glimmer.md:4, docs/models/nemochonk.md:4) - but the rule is worded per word, and the report's "No word 'new' ... (checked by grep)" claim is off: finding N1 |
| 6. Finish with REPORT-model-pages-b-142.md | done - 9ca69a883b. Its six text-vs-code differences: five verified accurate by me (Inkling Strata sizes vs tools/ik2/download.json's 10,471,526,400 / 14,348,316,672 / 19,346,685,952 B; Qwen4's UD-Q6_K table also 21.8 GB per families/qwen4.py's engram_gib; ERNIE's context rule per saguaro.py:11467-11478 and families/ernie.py:29; ERNIE's files unpinned per tools/ds4/download_ernie55.json's empty "files"; Inkling's 72.3/1456 quoted from ref/SPEEDS.md as item 3 requires), the sixth wrong: finding L2 |

## Findings

H1 (High) - both Qwen pages state as "not supported yet" a Turbo feature the tree supports and the page
shows. docs/models/qwen3.8-flash-next.md:90 ("Turbo's expert skipping: `saguaro-qfn` skips no experts, so
the page hides the Skip choice.") and docs/models/qwen4-35b-a3b.md:94 ("Turbo: the engine skips no
experts, so the page hides the Skip choice.") are wrong on both the reason and the behaviour:

- The QFN engine applies the live Turbo expert skip and says so: serve/server.py:5130-5138
  ("The engines do (GLM, DeepSeek, MiniMax by their SeqTurbo bars, QFN since its s1 residency-table
  skip) ... only a QFN started from an older build ... answers false and the page hides the Skip
  choice"), engines/qfn/src/program/generate.cpp:14344 prints "INFO turbo_skip=1" unconditionally at
  load ("the page offers Skip"), engines/qfn/src/core/verify.cpp:2450-2456 carries the skip through
  TurboRoute with the residency table, and serve/models.py:1318-1319 says QFN's lossy speed "lives
  wholly in that live half".
- The page shows the Skip choice for such a build: serve/web/turbo.js:146,154,196 and
  serve/web/chat-view.js:432 hide it only when the server reports turbo_skip false; docs/SETTINGS.md:562-563
  ("The Skip choice only shows where the engine applies it (a QFN from before its skip build says so and
  the page hides it)"). Only pre-skip builds hide it, and this engine reports the key (the INFO line and
  turbo_skip_supported both date to 539d91149d, before this branch's base).
- The claim was carried over from the stale docs/MODELS.md:466 ("no live Turbo (the engine skips no
  experts)") and then strengthened ("the page hides the Skip choice" appears in no document). Plan item 2
  binds: where text and code differ the code is right, and the difference goes in the report. Neither
  happened. A user reading these pages would believe a shipped, visible feature does not exist.

Fix: rewrite the two bullets to what the code does (the live per-request Turbo's expert skipping runs on
this engine and the page offers Skip where the engine reports it; the Turbo button's engine half sets the
MTP drafter and no skip rows for QFN), and list the MODELS.md:466 difference in the report. MODELS.md
itself stays untouched (plan item 4).

M1 (Medium) - docs/models/inkling-2-mini.md:16-17: "The setup's pick on one or two NVIDIA cards under 24
GB, or one 16-23 GB AMD card, where no Qwen3.8-Flash-Next quant runs." The AMD floor is wrong against the
code: families/ik2.py:74 (AMD_MIN_GB = 11.0, "a 12 GB AMD card as the driver reports it") and
families/ik2.py:353-367 (one RDNA 3 / 3.5 / 4 card of 12 GB or more) - saguaro.py:15014-15017 picks Inkling
on exactly one such card (under 24 GB) where no QFN quant runs (QFN needs ~15 GB+: families/qfn.py:68), so
the pick range is 12-23 GB, not 16-23. The page is also internally inconsistent with its own intro bullet
(inkling-2-mini.md:11-12: "AMD on one RDNA 3 / 3.5 / 4 GPU of 12 GB or more"). "16-23 GB" is copied from
the text (docs/MODELS.md:54, docs/SETUP.md:130, docs/AMD_SAGUARO.md:16 - the last of which contradicts
itself in the same sentence: "a 16 GB card with 96 GB of RAM gets Qwen3.8-Flash-Next in UD-Q4_K_XL").
Plan item 2: the code is right; the difference was not listed. Fix: say 12-23 GB (or "12 GB or more, under
24 GB") and list the MODELS.md:54 / SETUP.md:130 / AMD_SAGUARO.md:16 difference in the report.

L1 (Low) - docs/models/qwen4-35b-a3b.md:17: "one Tesla T4 with 70 % of them in pinned RAM writes 43.6
tokens/s." The figure is not in ref/SPEEDS.md (the 1x Tesla T4 Qwen4 cell is empty) nor in
ref/BENCHMARKS.md; it is the project's existing figure from docs/MODELS.md:406 / docs/SETUP.md:95 /
CHANGELOG.md:1962. It carries its machine and is not invented, so the spirit of item 3 ("no figure of your
own, no promise") holds - but the letter ("Speeds only from ref/SPEEDS.md and ref/BENCHMARKS.md") does
not, the report's "Speeds only from ref/SPEEDS.md and ref/BENCHMARKS.md" claim does not disclose it, and
the bullet's neighbour attributes "All figures: SPEEDS.md", which a reader will extend to it. Fix: drop the
figure, or keep it and name its source (docs/MODELS.md) in the page or the report.

L2 (Low) - the report's METAL.md anchor claim is wrong: REPORT-model-pages-b-142.md:57-59 and :81-82 say
docs/METAL.md "carries no such headings or anchor tags, so those anchors do not resolve" and ask whoever
owns METAL.md to add them. It already carries them: docs/METAL.md:27 `<a id="qwen4"></a>` and
docs/METAL.md:158 `<a id="inkling"></a>`. My link/anchor check (script, all relative links and anchors on
the five pages, heading slugs plus `<a id>` tags) resolves every target, including both METAL.md anchors.
The pages are fine; the report sends the manager on a task that is not owed. Fix: correct the report's
note 6 and open question 3.

N1 (Nit) - docs/models/ernie-5.5-flash.md:12 uses the word "new" ("its next turn reads only its new
tokens") against plan item 5's "No word 'new' on the pages"; the report's "No word 'new' and no version
history on any page (checked by grep)" is therefore inaccurate (grep -w finds it). The use is functional,
not the marketing/version pattern the rule targets, so rewording ("only its newest tokens" reads worse;
"only the tokens it has not read" works) is the coder's call - but the rule is worded per word and the
report's verification claim should not overstate.

N2 (Nit) - the report's line-count table counts inconsistently: qwen3.8-flash-next.md as 94 (content
lines; the file has no trailing newline, wc -l says 93) while the other four use wc -l (qwen4-35b-a3b.md
is 99 by wc, 100 content lines). All are inside 60-130 either way; no action owed beyond consistency.

N3 (Nit) - docs/models/qwen4-35b-a3b.md:30-31 "Every quant is a folder of two files - the model, and its
n-gram table" is imprecise: the page itself says two sentences on (line 55) that Q8_0 is ggml-org's "in
three files" (models.json's roles: header, model+table, model). The looseness is inherited from
docs/MODELS.md:389-390 and the page self-corrects; "Every unsloth quant" would be exact.

## What I verified (and it holds)

- Speeds, all against ref/SPEEDS.md / ref/BENCHMARKS.md with their machines: Qwen3.8 - 4x T4 45.4/953,
  37.3/61.1/95.0 for one/two/four chats, RX 9070 XT ~40/524, P40 17.8/411 (IQ3_S), M2 Max 10.5/169
  (IQ3_S); Qwen4 - 2x T4 86-94/1535-1635, RX 9070 XT 108.6/4438, P40 84.0/917, 2x P40 87.0/1409, M2 Max
  62.0/635 (IQ3_XXS) and 17.2/317 (UD-Q4_K_XL streamed); Inkling - 1x T4 ~40/~840, 2x T4 72.3/1456,
  RX 9070 XT ~71/~1670, M2 Max 35.9/442; Ling - 4x T4 32.0 at 131072 (25.2 drafting off), RX 9070 XT
  37.5/1806 at 32K (2K read); ERNIE - P40 11.5 writing, 76/63 at 2K/8K, 2x P40 split 12.9 with reads
  unchanged (ref/BENCHMARKS.md:41-42). The Inkling 2-T4 quote (72.3/1456) follows item 3 over
  INKLING2-MINI.md's ~51/~1100 - the report discloses the two documents' different layouts, as the plan
  asks.
- Files, sizes, defaults, ids, against the code and manifests: Qwen3.8 - 111.3 / 188.2 / 83.6 / 58.4 /
  112.5 GB and the default ud-q4_k_xl, the ids `-q8_0` / `-iq3_s` / `-coder-iq1_m` / `cyber-frost`
  (tools/qfn/download.json, tools/maya_quants.py:244,260-267), vision tower 0.9 GB (907,542,944 B) with
  every file set, Lamina MTP 0.8 GB; Qwen4 - the ladder 22.3 / 23.4 / 26.6 / 28.7 / 36.2 / 50.9 / 49.0 GB
  with UD-Q4_K_XL the default (tools/qwen4/models.json), tables 11.5 / 15.4 / 21.8 GB (engram_gib: IQ and
  Q4 rows 11.5, Q5 15.4, UD-Q6_K and above 21.8 - the report's disclosure is exact), Q8_0 in three files
  with no MTP block and its own 2 GB drafter file, DMTP opt-in `--draft dmtp` 0.7 GB, mmproj 0.9 GB
  (899,283,200 B), `--qwen4-quant` takes any catalog quant by key, type or alias (saguaro.py:13745);
  Inkling - 17.6 GB GGUF default (+0.6 GB tower = 18.3), Strata 19.3 / 14.3 / 10.5 per
  tools/ik2/download.json, drafter 0.4 GB; Ling - 36.9 / 46.0 / 59.2 GB (Maya-L two shards), about
  48 / 56 / 68 GB of VRAM + RAM at 262K (docs/MODELS.md:283-285), mmproj 0.9 GB (869,332,480 B), no fixed
  default; ERNIE - 65 / 81 / 127 GB (saguaro.py:290), the ids `ernie-maya-xs` / `ernie-s` / `ernie-m` all
  resolve (tools/maya_quants.py:483-486), files not pinned yet (download_ernie55.json's empty "files";
  saguaro.py:11408-11414 refuses with the --model-dir instruction the page quotes), saguaro-ernie55.json.
- Contexts, defaults, fit rules: Qwen3.8 - menu 32,768-1,048,576, one card 65,536 ("measured there:
  prompts up to 60K" - families/qfn.py:38), split 262,144 or 1M where the RAM pins it (families/qfn.py:360-371),
  K/V INT8 ~12.7 KB a token with the newest 32,768 on the cards (families/qfn.py:62,66), Mac menu
  16,384-262,144 (saguaro.py:14747), expert tier "RAM less 20 GB, never above the expert bytes"
  (tools/qfn/download.json's "_", families/qfn.py:244-248), mismatched pair -> larger card holds the model,
  smaller an expert cache (families/qfn.py:559-577), scale-down warns and confirms (saguaro.py:12283-12284);
  Qwen4 - 40 layers / 10 full attention / engram at layer 2 (models.json geometry, ple_layer_ids [2]),
  K/V int8 0.3 GB resident, 2.6 GB at 256K, 10.3 GB at 1M (families/qwen4.py:251-256, verified by
  computing kv_pinned_gib), default context rule (models.json's "_", docs/MODELS.md:454-457), split in
  proportion to VRAM with the last card (output head) taking fewer (docs/MODELS.md:446-448,
  families/qfn.py:532-549), T4 clock lock command as the setup prints it (saguaro.py:15441,
  docs/TUNING.md:54); Inkling - menu 32,768-1,048,576, 32K on one 16 GB card, 131,072 on two
  (families/ik2.py:73), up to 256K/128K on one 24 GB card, 128K on one AMD 24 GB card (docs/
  INKLING2-MINI.md:27-28), FP16 default with FP8 offered (families/ik2.py:58,66), --parallel up to 8 where
  one GPU holds every expert (families/ik2.py:35-37), four conversations kept aside
  (docs/INKLING2-MINI.md:171), setup asks first, larger first (saguaro.py:2120); Ling - menu 8,192-1,048,576
  (families/ling.py:31), trained 262,144, cache 8,064 B FP16 / 4,704 8-bit (docs/LING.md:70), elastic start
  4,096 positions (families/ling.py:64-65), 16 conversations at 32K / 3-4 at 262K on a 24 GB-class card
  (docs/LING.md:98-99), first-start measurement kept beside the model, --calibrate clears it, display card
  last (docs/LING.md:81-85); ERNIE - menu 32,768-1,048,576 (families/ernie.py:28), elastic caches cost what
  a conversation writes (docs/ERNIE55.md section 4), recommendation "largest whose worst-case caches fit
  beyond the quant's files, else the smallest" (saguaro.py:11467-11478), the 2x P40 split "about nine
  times the experts in VRAM" (5,422 vs ~600, ref/BENCHMARKS.md:41) and 12-17 % faster with reads
  unchanged.
- Thinking, sampling, effort maps: Qwen4 - xhigh/high/low/off with high the default, max->xhigh,
  medium->high, none/off->off (serve/frontend.py:50, docs/MODELS.md:469-471), thinking set 1.0/0.95/20 and
  the thinking-off recommendation 0.7/0.8/presence_penalty 1.5 (tools/qwen4/models.json:12-20); Qwen3.8 -
  client words map onto the template's low/medium/xhigh (serve/frontend.py:463), thinking off rendered by
  the template; the xhigh default and 1.0/0.95/20 "the model's own" have no direct in-repo source (the
  template and general.sampling live in the GGUF) but match the family's documented behaviour
  (docs/SETTINGS.md:2766-2773 for the fine-tune, "as its Qwen base writes thinking off"); Ling - one
  switch on by default, Off really off (tools/ling/chat_template.jinja:8-14, docs/LING.md:110-111), 1.0/0.95/20
  from inclusionAI's generation_config; ERNIE - low/medium/high/none by Baidu's encoder, 1.0/0.95 with the
  top_p 1.0 warning, prompt-lookup drafter by default, `--suffix-draft 0` off (docs/ERNIE55.md:35-45,
  saguaro.py:11486); Inkling - Off/Low/Medium/High/Max with High the default, 1.0/1.0/no top-k
  (docs/INKLING2-MINI.md), drafting on where measured to pay, auto elsewhere.
- Licences: Qwen Community License 1.0's two conditions (100M MAU / 20M USD display clause; MaaS / AI Work
  Assistant separate licence, internal use exempt - LICENSE.qwen-community-1.0:7-9); Apache-2.0 for Qwen4,
  Inkling, ERNIE (LICENSE.qwen4, LICENSE.ernie55); MIT for Ling.
- Structure and hygiene: headings and order match ref/glimmer.md plus the plan's experts section on all
  five; every relative link and anchor resolves (script; the METAL.md anchors exist as `<a id>` tags);
  no absolute path outside the repo and no secret on any page (grep); no version history; README.md and
  docs/MODELS.md untouched; serve/qfn_engine.py untouched (its generator is gone since 12-05, direct
  edits would be correct - it did not change); six commits, one per page plus the report, nothing pushed.
- D-069: clean - the branch adds no code and no decision; the pages' pick/support descriptions key on
  memory and capability (24 GB or less / under 24 GB / 12 GB or more / Pascal 6.x / sm_75), as the code
  does (saguaro.py:15003-15017, families/qfn.py:44-68, families/ik2.py:39-74); product names appear only
  as examples of a capability class, as in the existing documents.
- The report's five verified differences (Strata sizes, Qwen4 table sizes, ERNIE context rule, ERNIE
  files unpinned, Inkling 2-T4 figures) are all accurate against the code - H1 and M1 are oversights next
  to checked work, not a pattern.

## Checks the brief names that do not apply to this branch

- Behaviour with the feature OFF unchanged, locks, nested acquire, threads, stdout interleaving: no code
  changed, nothing to check.
- A generated file changed only via its source + generator: serve/qfn_engine.py is not in the diff.
- Tests that really exercise the change: the plan names no test modules and the change is documents only;
  the report says so and I concur. My own verification stands in for it (above).
- Paths outside the repo, secrets: none (grep and the link check above).

## GPU / HIP / CUDA

- No source file changed: no CUDA target to build (nothing touched that a target covers), and no changed
  file has a HIP part, so no HIP syntax check was run - there is nothing to compile (stated per
  instructions; no configure, no sweep).
- No GPU was run: no CUDA/HIP test binary, no engine, no nvidia-smi or rocm-smi load.
- Card checks owed to the manager: none. A docs-only change has nothing for a card to show; the coder's
  report says the same and I concur.

## Verdict

FIX-FIRST - H1 puts a shipped, page-visible feature under "Not supported yet" on two of the five pages
against the tree's own code, and M1 and L1 are the text-vs-code and source deviations plan items 2 and 3
require to be resolved in the code's favour and listed in the report; the report's verification claims
(L2, N1) are likewise inaccurate. Every fix is a documentation edit the coder can make here - no manager
action, no missing tool or file, no scope decision - so nothing is blocked and no BLOCKED.md is written.