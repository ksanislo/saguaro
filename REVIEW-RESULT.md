VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - models-docs-14 (review of git diff 44f97cb49..HEAD on saguaro/q1-models-docs-14)

Docs-only diff: README.md +2, docs/models/glimmer.md +130 (new), docs/models/nemochonk.md +136 (new),
REPORT-models-docs-14.md (the report). No code, no generated file, no test surface, no paths outside the
repo, no secrets. Every plan item is complete against the plan's three named verification sources - I
re-checked the citations independently (below) - so no FIX-FIRST driver fires. The findings are
currency/completeness issues against LATER pinned reads that live on sibling branches (nc-n1-7-setup,
flash-plan r3), not against the named sources: two are significant and must be corrected before the
pages ship with the models, but they do not block this merge, because the pages are dormant until the
1.4.x release (the pages say so themselves), the file table is re-derived at ship time anyway (nc-n1-7's
per-host defaults are TODO markers until G3), and the decision the corrected table hinges on - which
publication the setup offers as the BF16-dense option - is the manager's and is pending (nc-n1-7's own
review, nit N2).

## Findings, by severity

### Significant - fix before the pages ship with the models

- **N1. The MXFP4+BF16 row describes a file the repo's own pinned read says does not exist.**
  docs/models/nemochonk.md:59 - "MXFP4+BF16 | ggml-org | 59.9 GB | the release bytes: MXFP4 experts, BF16
  everything else - setup's primary". The row follows ref/PLAN-nemochonk.md:67 and :131 (a named source),
  but the 2026-12-20 header read - ref/gguf-headers-nemochonk.md:9-10 on saguaro/q1-nc-n1-7-setup, read
  from the HF trees with sha256 pins - records: the ggml-org file as published is 53,382,640,032 B =
  53.38 GB, MXFP4 experts plus **Q8_0** dense, not BF16 dense; "59.90 GB matches no file in any
  NemoChonk GGUF repo (fetched 2026-12-20)"; and the BF16-dense layout is unsloth's UD-Q8_K_XL
  (58,024,759,744 B = 58.02 GB), whose offering is the manager's call. So the row's repo, size and
  composition all fail against the latest evidence, and no decision yet taken makes it right. The
  nc-n1-7 review (f008252d5) already flags the same staleness ("the plan's '(+BF16 parts)'/59.90 GB ...
  labels verified stale against the HF API"). At ship time this row must be re-derived from
  saguaro/q1-nc-n1-7-setup's tools/nemochonk/models.json (pack mxfp4) after the BF16-dense decision.
- **N2. The UD-Q4_K_XL row's composition contradicts the pinned header read, and the report's
  "no source carries its size" premise is false.** docs/models/nemochonk.md:61 - "the K-quant file:
  Q4_K / Q5_K / Q6_K experts; the engine reads them (size as published)". The engine does read those
  expert types (041fc1620 on saguaro/q1-nc-n1-1-model; models/nemochonk/moe/moe_types.hpp:8 there), but
  ref/gguf-headers-nemochonk.md:23 (nc-n1-7 branch, sha256-pinned) records the published file as 53.38 GB
  over two shards, "the same composition as ggml-org's MXFP4 file (no Q4_K tensor in either shard,
  despite the name)". REPORT-models-docs-14.md:92-93 and the open question 4 (REPORT:126-127) say the
  size is "absent from every source in the tree" - false by the report's own branch-reading standard (it
  git-shows gl1-6, nc-n1-1 and flash-plan r3): the size (53.38 GB, two shards, sha256s) is in
  saguaro/q1-nc-n1-7-setup's tools/nemochonk/models.json (pack ud_q4_k_xl) and ref/gguf-headers-nemochonk.md:23,
  both readable with git show, and the catalog commit (16:37-16:51) predates the page's commit (16:53).
  The report discloses the flash-plan r3 and nc-n1-1 sources beyond the plan's list but does not mention
  nc-n1-7 at all - the family's own setup catalog, the most relevant beyond-the-list source. The manager
  should not "fill the size from the Hugging Face tree at ship time" per open question 4; the pinned
  answer exists, and the composition claim needs correcting with it.

### Minor

- **N3. The Nano mmproj row carries the tower's BF16 weight size, not the published file's.**
  docs/models/nemochonk.md:64 - "the Pixtral picture tower (1.67 B parameters, 3.34 GB in BF16)". The
  3.34 GB BF16 figure is ref/PLAN-nemochonk.md:124's weights line, but the published file is
  mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf, 1,827,190,752 B = 1.83 GB Q8_0
  (ref/gguf-headers-nemochonk.md:19; nc-n1-7 catalog). In a file table's Size column it reads as the
  file's size. (The Flash mmproj row, 1.9 GB, matches its published 1.86 GB Q8_0 file - fine.)
- **N4. The Nano file table omits the MTP drafter file every pack carries.** All four nc-n1-7 packs
  (mxfp4 / q2_k / ud_q4_k_xl / ud_iq2_xxs) include mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf,
  3.53 GB (ref/gguf-headers-nemochonk.md:20). docs/models/nemochonk.md:57-64 has no MTP row, though the
  Flash table lists its MTP (:72) and the Drafting bullet (:107-108) rests on that file - a user on a
  small host is not told a 3.53 GB drafter file ships with the pack. (The task plan's own file list also
  omits it, so the plan's check passes; this is a completeness gap in the deliverable.)
- **N5. The mortar Nano cell invents an SSD tier no source has.** docs/models/nemochonk.md:121 - "~75-90%
  of the experts on the CPU's AVX-512 lane, the rest read from the SSD". ref/PLAN-nemochonk.md:54 and
  :253, and the nc-n1-7 catalog's mortar row, put the rest on the card (~11% MXFP4 slots, 5.2 GiB) and
  on the CPU lane (RAM); no source has SSD streaming for Nano on mortar (SSD streaming belongs to Paul's
  MXFP4+BF16, the Mac's remaining experts, and Flash on small hosts). The error is conservative in
  direction (more SSD than reality) but misstates the data path.

### Observations (no action needed to merge)

- **O1.** The page's NemoChonk download notice quotes ref/PLAN-nemochonk.md:101-102 verbatim ("a MaaS
  business or a >$1B organisation needs Mistral's commercial licence") - the plan's wording, correct per
  the plan's check. The nc-n1-7 catalog's actual notice is a two-line version (same substance, plus the
  LICENSE.mistral5 line). Quote the catalog's at ship time. LICENSE.mistral5 itself is not on this base
  (it arrives with the nc-n1-7 merge); the name is cited by ref/PLAN-nemochonk.md:100, so the plan's
  file-name check passes.
- **O2.** The Glimmer page's importable sizes (Q4_K_M 19.3 GB, UD-Q6_K_XL 26.3 GB, docs/models/glimmer.md:61-63)
  follow ref/PLAN-glimmer.md:44-45's rounding; the gl1-6 catalog's bytes (19,246,235,712 = 19.25 GB;
  26,245,435,936 = 26.25 GB) round to 19.2 / 26.2. The plan's own rounding, not invented - noting only
  for ship-time consistency with the catalog.
- **O3.** The README line sits directly under the model-list tagline (README.md:21) rather than inside
  it; the plan says "link both from README's model list". The links resolve, and the coder disclosed the
  placement (report open question 1). Static check of the doc gates: test_models_doc reads docs/MODELS.md
  only (untouched); test_docs_new_engines' PAGES is a fixed set that excludes the new pages, and its
  README assertions (the Tested-on / SETUP / SPEEDS links, the AMD wording, the no-upstream-names check)
  are untouched by the added line; test_readme_models reads only the "## Tested on" table, which the new
  line (above that heading) does not enter. No gate regressions from this diff.
- **O4.** The IQ2_M treatment is correct: the plan's own ref/ DECISIONS source supersedes the plan's list
  (ref/DECISIONS-ken-nemochonk.md:41 Q12-revised - "ggml-org no longer publishes IQ2_M (its small file is
  Q2_K 44.2 GB)"; the manager amendment 64dab8bca "no IQ2_M is published"; ref-q2k-header.txt at the
  root). The page carries the Q2_K row with the history noted (docs/models/nemochonk.md:60) and keeps
  IQ2_M out of the offered set, disclosed as open question 3. Corroborated: the nc-n1-7 catalog fills
  "the IQ2_M slot" with the Q2_K pack.

## What checks out (the plan's verification list, re-run independently)

- **saguaro/q1-gl1-4-server-family** (confirmed an ancestor of HEAD): every Glimmer setting the page
  cites is in-tree and matches - serve/glimmer_encoding.py:46-52 (EFFORT low/medium/high/xhigh = 8/32/256/512,
  DEFAULT_EFFORT xhigh, OFF_EFFORT low per #35191, ANSWER_RESERVE 32768, SAMPLING 1.0/0.95/64, the
  `<|end_of_text|>` / `<|eot|>` stops), :268-279 ("max" reads as xhigh, off = low), serve/families/glimmer.py
  (ATEM, deferred tools + tool_search, required-call prefill), tools/maya_quants.py:490 (the
  saguaro-glimmer engine name). docs/models/glimmer.md:92-98 matches all of it.
- **saguaro/q1-gl1-6-setup** (git show): tools/glimmer/models.json - the default pack's three file names,
  sizes and sha256 pins (15.69 / 1.88 / 1.66 GB), the mangonel-only ggml-org Q8_0 extras (model 29.6 GB +
  drafter + mmproj), the ggml-org / unsloth importable sets, NVFP4 recognised-never-offered, the four host
  profiles with their fit figures, the two-line notice (quoted verbatim at docs/models/glimmer.md:32-35),
  LICENSE + USAGE_POLICY.md, never_default; tools/glimmer/setup.py:34,48,219-220 (ENGINE saguaro-glimmer,
  CONTEXT_MAX 1048576, the about() hardware line the page's reach sentence mirrors).
- **ref/PLAN-glimmer.md + ref/DECISIONS-ken-glimmer.md**: the architecture (52 layers = 39 local window
  2048 + 13 global NoPE, GQA 32 Q / 2 K/V of 128, sigmoid output gate, SwiGLU 6656 -> 19,968, 202,048
  vocab, tanh softcap, ViT-G/14 50 layers, DFlash-2 5 layers block 16 - :36-41), the K/V table (4,160 B
  INT4 g32 default / 6,760 B INT8, 0.51/1.02/4.06 and 0.83/1.65/6.60 GiB - :181-182), the 82 MB ring +
  42 MB drafter K/V (:184-185), the vision limits (4,096 tokens / 2 fps / 600 frames / 256 per frame /
  compression 4 - :143) and the ~1.8 GiB one-card loan (:276-277), the fit table (3.47 GiB + 4/18/34,
  12.80 GiB ~360K, 13.89 + 1.74, 14.60 GiB 1/6/12, ~12.8 GiB 0/1/3, 13.89 GiB 1/5/10 - :287-296), and
  Q3/Q5/Q9/Q11/Q13/Q14/Q16/Q17 as cited. No invented number: no tok/s anywhere on the page; the
  conversation counts and GiB figures are the plans' pre-engine arithmetic, labelled as such.
- **ref/PLAN-nemochonk.md + ref/DECISIONS-ken-nemochonk.md**: the geometry (95.2 B / 6.7 B; 32 GDP / 8 DSA
  / 28 latent-MoE / 4 dense; 512 MXFP4 experts in a 768 latent, top-10, BF16 shared; 262K Tekken; MTP
  depth 3; Pixtral - :9-12; Flash 92 sublayers 40/12/36/4 and 215.6 GB experts - :380-382), the licence
  and both notice lines verbatim (section 2), the context table (4,752 B / 4.98 GB main K/V, 1,188 B /
  1.25 GB indexer keys, 31.7 MB GDP state, 6.23 GB / 5.80 GiB at 1M - :18, :151-155), the NoPE-native 1M
  (:157-158), the reasoning efforts / sampling / [TOOL_CALLS] / MTP greedy-identical (:319, :343), the
  Flash file set (Q10-revised, digit for digit), NR9's community-quant guard (:402), and Q2/Q5/Q6/Q11/Q12/Q13/Q14
  as cited. The Flash repo names, the Xylolabs/magnitudedev MTP+mmproj details and the "geometry from the
  file itself" line are from the disclosed flash-plan r3 (scratch copy cross-checked: c793fe522's
  PLAN-nemochonk.md:37-39, :90, :257, :638).

## The brief's other checks

- Correctness bugs: the findings above (docs content only; no code to be wrong).
- Behaviour with the feature OFF: N/A - docs-only diff, no code path touched; the tree's behaviour is
  byte-identical apart from the added text.
- Locks / threads / stdout interleaving: N/A (no code).
- Generated file: serve/qfn_engine.py untouched (diff is 4 files, none generated).
- Tests that exercise the change: the plan names no test module (docs only), so none were run - the report
  is right. The standing doc gates read a fixed page set that excludes the new pages (O3); no regression.
- Paths outside the repo / secrets: none - the pages carry only relative repo links (../MODELS.md,
  ../README.md, both resolve) and Hugging Face URLs; no filesystem paths outside the repo, no secrets.
- Attribution lines: none in the five commit messages.

## Plan conformance

| # | Plan item (PLAN-models-docs-14.md) | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Write docs/models/glimmer.md and docs/models/nemochonk.md in the repo's plain style | done | 6d0ce7d4b, 45fca5708 (both pages exist, plain prose + tables) |
| 2 | What each model is (sizes) | done | docs/models/glimmer.md:10-20 (27.8 B + 1.8 B, dense, DFlash-2); docs/models/nemochonk.md:18-29 (95.2 B / 6.7 B; 422 B / 24 B) |
| 3 | Licence + Ken's notices: Glimmer's Usage Policy two-line notice (Q16); Mistral's licence | done | docs/models/glimmer.md:22-35 (two-liner verbatim vs gl1-6 catalog notice); docs/models/nemochonk.md:31-46 (Mistral 5 Ecosystem Open-Weight, MaaS clause, plan section 2 notice verbatim) |
| 4 | Which published files setup offers per host class (Glimmer: Meta INT4 Q4_K + dflash + mmproj, ggml-org Q8_0 on big hosts; NemoChonk: Nano MXFP4 / UD-Q4_K_XL / IQ2_M / UD-IQ2_XXS + Flash) | done | docs/models/glimmer.md:37-64 + per-host table; docs/models/nemochonk.md:48-79 + :112-123. IQ2_M carried as the Q2_K small file per the plan's own ref/ DECISIONS (Q12-revised + 64dab8bca), disclosed (report open question 3, O4 above); content-currency findings N1-N4 above apply to the Nano table and must be corrected at ship time |
| 5 | Context limits | done | docs/models/glimmer.md:66-79; docs/models/nemochonk.md:81-94 |
| 6 | Pictures / video | done | docs/models/glimmer.md:81-88 (tower streamed, CPU fallback, limits); docs/models/nemochonk.md:96-99 (pictures only - video not in the family's support, per the plan) |
| 7 | Reasoning effort | done | docs/models/glimmer.md:92-94 (8/32/256/512, xhigh default, off = low, 32K reserve); docs/models/nemochonk.md:103 (low/high/max) |
| 8 | What is not supported yet (Turbo, ablation) | done | docs/models/glimmer.md:126-130 (Turbo = {} per Q14, NVFP4, extra model per Q17); docs/models/nemochonk.md:129-136 (Turbo, ablation/steering, SYCL, family-only planner per Q13; FP8 per Q6) |
| 9 | Speeds: "(measured at release)" placeholders, never invent a number | done | docs/models/glimmer.md:122-124; docs/models/nemochonk.md:125-127; no tok/s figure anywhere on either page (grepped) |
| 10 | Link both from README's model list | done | 7e21ff833 (README.md:21, sub-line under the tagline linking both pages; links resolve; placement disclosed as report open question 1, O3 above) |
| 11 | Check every setting / file name cited exists on saguaro/q1-gl1-4-server-family, saguaro/q1-gl1-6-setup or the plans in ref/ | done | REPORT:58-106; re-run independently in this review (above) - every glimmer citation checks out against gl1-4 in-tree + gl1-6 git-show + ref/PLAN-glimmer.md; every nemochonk citation against ref/PLAN-nemochonk.md + DECISIONS + the disclosed r3 / nc-n1-1 sources. Findings N1/N2 are against later sibling-branch reads outside the plan's list (nc-n1-7 was unmerged and unreviewed at report time) - the plan's check itself passes |
| 12 | Commits on the local branch | done | 6d0ce7d4b, 45fca5708, 7e21ff833, bacb3370c + the report 216547bcf, all local on saguaro/q1-models-docs-14; the push is the manager's (REVIEW-BRIEF 12-20) |

No plan item is un-done, and nothing was passed over for later - the report's seven open questions are
genuine manager decisions (README wording, MODELS.md rows at ship time, IQ2_M confirmation, the UD-Q4_K_XL
size - see N2 for its correction - the status lines, the Mac row, the Flash small-host rows), not
deferred work.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff is
documentation only and cites no house rule ids - the decision ids it does cite, Q16/Q12-revised/Q10-revised/
Q13/Q14/Q6/Q2/Q11/Q17/D-008/D-041, were verified against ref/DECISIONS-ken-glimmer.md,
ref/DECISIONS-ken-nemochonk.md and ref/PLAN-nemochonk.md:402).

## Verification this review ran

- HIP syntax check, run myself as the brief names it (the report's claim re-verified, not taken on trust):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -> rc 0, "src/ 101 of 101, engines/qfn 82
  of 82 HIP compiles clean for gfx1201" (my log: scratch/hip-check-review-models-docs-14.log,
  gitignored; the coder's scratch/hip-check-models-docs-14.log matches).
- CUDA build: the plan names none, and the diff is docs-only with no CUDA/HIP source - nothing to build;
  the task's CUDA instruction is conditional on the plan naming it, and it does not.
- Test modules: the plan names none, so none were run (the doc-gate static analysis in O3 covers the
  diff's only test surface).
- GPU work owed to the manager: none from this change - a docs diff runs nothing on a card. The models'
  own card gates (GL1.x's G2/G3/G4, N1.8's harness rows) belong to those tasks, not this plan.

## For the manager

1. Ship-time action (before the 1.4.x pages go live with the models): correct the NemoChonk Nano file
   table per N1-N4 from saguaro/q1-nc-n1-7-setup's tools/nemochonk/models.json + ref/gguf-headers-nemochonk.md
   (the sha256-pinned reads) once the BF16-dense offer decision is made; correct report open question 4's
   premise (N2) so the size is not re-fetched needlessly; fix the mortar cell (N5). The Glimmer page
   needs no correction - every citation checks out.
2. The nc-n1-7 branch's own review already records the same staleness (its nit N2); merging both branches
   is consistent - the docs' table then just needs the pass above at ship time.
3. No GPU tests are owed from this change; nothing was pushed (the manager's job).