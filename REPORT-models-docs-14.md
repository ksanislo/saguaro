# REPORT-models-docs-14 - the user docs for the two new 1.4 models

Branch `saguaro/q1-models-docs-14` on `saguaro/q1-int-14o` (44f97cb49). Plan: PLAN-models-docs-14.md - docs only, no
code. CPU only throughout: no GPU, no engine, no card, no download. Nothing pushed; the commits are local, the push
is the manager's (the run environment denies `git push`, as int-14o's report recorded).

## What changed

| Commit | Files | What |
|---|---|---|
| `6d0ce7d4b` | `docs/models/glimmer.md` (new, 130 lines) | the user page for Muse Glimmer 1.5 30B |
| `45fca5708` | `docs/models/nemochonk.md` (new, 136 lines) | the user page for NemoChonk - Mistral 5 Nano and Flash |
| `7e21ff833` | `README.md` (+2 lines) | the model list links both pages |
| `bacb3370c` | both pages | the hardware-reach sentences smoothed |

**docs/models/glimmer.md** - what the model is (Meta's dense 27.8 B text + 1.8 B tower, the 52-layer
local/local/local/global pattern, the DFlash-2 drafter, the dense-reads-slower honesty note); the licence (Apache-2.0
+ the Muse Glimmer Usage Policy) with the two-line download notice quoted verbatim and `LICENSE` + `USAGE_POLICY.md`
installed next to the model (Ken's Q16); the Q5 default pack on every host - Meta's INT4 Q4_K
(`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` 15.69 GB + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` 1.88 GB +
`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` 1.66 GB, ~19 GB in all) - ggml-org's Q8_0 pack on the four-card host only
(Q5), the ggml-org / unsloth files importable as published, NVFP4 recognised but never offered (Blackwell-only);
the context limits (1,048,576 trained; the INT4 g32 K/V table 4,160 B/token - 4.06 GiB at 1M - the default as
trained, INT8 the setting, the 82 MB local ring, the 42 MB drafter K/V); pictures and video (the tower streamed per
encode, the CPU-encode fallback, the 4,096-token picture / 600-frame / 256-token limits, the ~150K-token video
arithmetic); the reasoning efforts (low/medium/high/xhigh = "Reasoning strength" 8/32/256/512, xhigh default,
"thinking off" = low per #35191, "max" reads as xhigh, answer_reserve 32K) and the sampling defaults (1.0 / 0.95 /
64); the ATEM tool calls; the per-host fit table (the plans' pre-engine figures, labelled as such, with the vision
loan and the D-008 game note); **Speed: "(measured at release)"** - no number invented; what is not supported yet
(Turbo = {} per Q14, NVFP4, and it stays an extra model per Q17).

**docs/models/nemochonk.md** - the family in two sizes, one plug-in, the user picks either at setup (Ken's Q10
revised), landing together in their own 1.4.x release; what Nano is (95.2 B / 6.7 B active; the 32 GDP / 8 DSA / 28
latent-MoE / 4 dense blocks, the 262K Tekken vocabulary, the MTP head depth 3, the Pixtral tower) and what Flash is
(422 B / 24 B active, 92 sublayers, its experts alone 215.6 GB); the Mistral 5 Ecosystem Open-Weight licence (the
"modified MIT" permissions, the notice condition, the MaaS / >$1B commercial-licence clause with its definition and
exclusions) with `LICENSE.mistral5` next to the model and the one-line download notice quoted verbatim (the plan's
section 2); published files only, no Saguaro-made quants (Q2/Q11) - Nano: ggml-org MXFP4+BF16 59.9 GB (the primary),
ggml-org Q2_K 44.2 GB (the small file - ggml-org no longer publishes IQ2_M, Q12 revised), unsloth UD-Q4_K_XL (the
engine reads its Q4_K / Q5_K / Q6_K experts; no size in any source, left "as published"), unsloth UD-IQ2_XXS 26.76
GB (the P40's default at 256K), the community IQ3_S+Q8 45.9 GB (KL 0.0197 per its notes), the mmproj; Flash: ggml-org
MXFP4 233 / Q2_K 192 + MTP 9.4 + mmproj 1.9, Xylolabs IQ1_S 92 .. Q3_K_XL 197, magnitudedev IQ2_XXS 125 (Q10
revised); the context limits (1M native - NoPE + recurrent, no YaRN; the int8 K/V + indexer-keys table, 6.23 GB at 1M,
Q5; the P40's 256K default with the 1M warning / red bar, never refused); pictures (Pixtral via the mmproj; pictures
only - no video in the plan); the reasoning efforts (low/high/max), the sampling defaults (1.0 / 1.0 / min_p 0.005),
the [TOOL_CALLS]/[ARGS] tool calls, the MTP drafting verified greedy-identical; the per-host fit table (the plans'
pre-engine figures); **Speed: "(measured at release)"**; what is not supported yet (Turbo, ablation/steering, a
family-only planner, SYCL - Q13; FP8 - Q6; Saguaro-made quants - never).

**README.md** - one centered sub-line directly under the model-list tagline: "On the way in a 1.4.x release: Muse
Glimmer 1.5 30B ... and NemoChonk ...", linking `docs/models/glimmer.md` and `docs/models/nemochonk.md`. The wording
keeps it honest that neither is offered until its release ships (the plans' Q1 / Q3-revised); the tree today cannot
run either (the GL1.1 / N1.1 engines and the setup registrations are not merged). **docs/MODELS.md was left alone
on purpose:** its at-a-glance table and model sections are for the models the tree runs today, each with a setup id
the two families do not have until they register (gl1-6 leaves the registration as GL1.1's hook); adding rows there
now would claim files and ids that do not exist. The manager may want MODELS.md rows at ship time.

## Verification (the plan's check: every setting / file name cited exists on saguaro/q1-gl1-4-server-family,
## saguaro/q1-gl1-6-setup or the plans in ref/)

- **saguaro/q1-gl1-4-server-family** - already merged into this base (an ancestor of HEAD): its
  `serve/glimmer_encoding.py` (the EFFORT map low/medium/high/xhigh = 8/32/256/512, DEFAULT_EFFORT xhigh,
  OFF_EFFORT low per llama.cpp #35191, ANSWER_RESERVE 32768, SAMPLING temperature 1.0 / top_p 0.95 / top_k 64, the
  stops `<|end_of_text|>` / `<|eot|>`, "max" -> xhigh), `serve/families/glimmer.py` (the ATEM format, the required
  call's prefill, deferred tools + `tool_search`) and `tools/maya_quants.py` (the glimmer sampling row, the
  `saguaro-glimmer` engine name) are all in this tree; every Glimmer setting the page cites is read from them.
- **saguaro/q1-gl1-6-setup** (read with `git show`, not merged): `tools/glimmer/models.json` - the default pack's
  three file names, sizes and sha256 pins, the mangonel-only ggml-org Q8_0 extras (model + dflash + mmproj), the
  ggml-org / unsloth importable sets (Q4_K_M 19.3 GB, BF16 55.7 GB, the UD-IQ2_XXS 10.7 .. UD-Q6_K_XL 26.3 GB
  ladder, NVFP4 never offered), the four host profiles with their fit figures and one-line readings, the two-line
  notice, the license files; `tools/glimmer/setup.py` - CONTEXT_MAX 1048576, the about() row ("about 19 GB of
  files", "NVIDIA from Pascal 6.1 on ... and AMD, the Mac inside metal-unify; tool calls, its ATEM thinking (the
  default xhigh), pictures and video"), the ENGINE name `saguaro-glimmer`.
- **ref/PLAN-glimmer.md + ref/DECISIONS-ken-glimmer.md** - the architecture and the numbers (the K/V table, the
  ring, the vision limits, the CPU slice, the game note, the conversation counts), Q3 / Q5 / Q9 / Q13 / Q14 / Q16 /
  Q17 as cited.
- **ref/PLAN-nemochonk.md + ref/DECISIONS-ken-nemochonk.md** - the geometry, the licence terms and the notice
  wording, the layout table (MXFP4+BF16 59.90 GB, IQ3_S+Q8 45.9 GB / KL 0.0197, IQ2_M's history), Q2 / Q5 / Q6 /
  Q11 / Q12 / Q12-revised / Q13 / Q10-revised as cited, the per-host fit, NR9's community-quant guard.
- **Beyond the three named sources, disclosed** (both are team-authored plan documents in this repo's history;
  neither is on the plan's verification list, so the manager should note them):
  - The **Flash repo names** (mistralai/NemoChonk-Flash-422B-A24B-Preview and the ggml-org / Xylolabs /
    magnitudedev `...-GGUF` repos), the "Xylolabs files carry no MTP drafter and no mmproj; magnitudedev's embed the
    MTP (beside a 6.5 GB MTP file and a 3.4 GB mmproj)" row, "the engine reads each file's geometry from the file
    itself" and the Mac Flash row ("IQ1_S the least") are from the **revised PLAN-nemochonk.md (r3) at the tip of
    `saguaro/q1-nemochonk-flash-plan`** (c793fe522, reviewed MERGE-WITH-NITS). The Flash sizes cross-check against
    ref/DECISIONS-ken-nemochonk.md Q10-revised digit for digit after its rounding (233.3 -> 233, 192.1 -> 192, 91.7
    -> 92, 175.2 -> 175, 196.7 -> 197, 124.7 -> 125; MTP 9.4 and mmproj 1.9 identical).
  - **UD-Q4_K_XL** (NemoChonk Nano, unsloth) is named by this task plan's own file list; its existence is backed by
    `saguaro/q1-nc-n1-1-model` (commit 041fc1620, "the UD-Q4_K_XL file's K-quant experts - Q4_K / Q5_K / Q6_K in the
    MoE library"; `models/nemochonk/moe/moe_types.hpp`: "the UD-Q4_K_XL file's K-quants Q4_K / Q5_K / Q6_K (N1.1;
    Q8_K activations too)"). **No source in the tree carries its file size**, so the page leaves the size "as
    published" rather than invent one.
- **IQ2_M** - the task plan lists it among Nano's offered files; the decision records supersede it as a current
  offer: ref/DECISIONS-ken-nemochonk.md Q12-revised ("ggml-org no longer publishes IQ2_M - its small file is Q2_K
  44.2 GB") and the manager amendment 64dab8bca in the history ("no IQ2_M is published"; the header attached as
  ref-q2k-header.txt). The page therefore presents the **Q2_K** row as ggml-org's small file and notes the IQ2_M
  history in that row, and keeps IQ2_M out of the offered set - following the decisions over the list. Flagged for
  the manager in case the list meant the community IQ2_M file (38.6 GB per ref/PLAN-nemochonk.md section 3), which
  the page's community row covers in kind (importable as published).
- **Speeds** - no number invented anywhere: both pages carry a "## Speed" section whose whole content is "(measured
  at release)", per the plan. The plans' ESTIMATE tok/s rows were left out; the conversation counts and GiB figures
  are the plans' capacity arithmetic and are labelled as pre-measurement figures in both pages.
- The host classes are written as hardware (a four-T4 server, one 16 GB card, a Tesla P40, a Mac) rather than the
  catalog's internal keys (mangonel / mortar / paul / mac), as the repo's user pages do; the mapping is the catalog's
  own host profiles.

## Tests run and their results

- The plan names no test module (docs only), so none were run.
- The standing HIP syntax check, run as the brief names it (the diff is docs-only - no GPU source - so this is the
  baseline sanity check the brief asks for, never deferred):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -> **rc 0**, "src/ 101 of 101, engines/qfn 82 of 82
  HIP compiles clean for gfx1201" (log: `scratch/hip-check-models-docs-14.log`, gitignored).
- No GPU work is owed to the manager from this change: a docs diff runs nothing on a card. The models' own card
  gates (G2 / G3 / G4, the card harness rows) belong to GL1.7 and N1.8, not to this plan.

## Open questions

1. **The README line's wording and place** - "On the way in a 1.4.x release" under the model tagline. If the manager
   wants the models named in the tagline itself, or a different phrasing at ship time, it is a one-line change.
2. **docs/MODELS.md rows** - left for ship time (the families have no setup ids until they register); noted above.
3. **IQ2_M** - the treatment above (the decisions over the task plan's list); confirm, or say whether the community
   IQ2_M file should be named explicitly.
4. **UD-Q4_K_XL's size** - absent from every source in the tree; fill it from the Hugging Face tree at ship time if
   the manager wants it on the page.
5. **The pages' status lines** ("It arrives in its own 1.4.x release; until it ships, Saguaro does not offer it") -
   true today, and to be dropped when the models' releases merge; flagged so it is not forgotten.
6. **The NemoChonk Mac row** - Ken's Q14 named IQ2_M ("32 GB = IQ2_M only"), a file ggml-org no longer publishes;
   the page says "the small file". Once N1.7's setup names the Mac's file, the row can name it.
7. **Flash on the small hosts** - the page says "streams from the SSD, with a warning", the plans' design (the
   r3 plan's stream-only rows, the D-041 warn-never-refuse pattern). The Flash landing's open questions (QF1-QF5 on
   the flash-plan branch - mangonel's NVMe, the G3 candidate set, magnitudedev's unidentified tensor) are Ken's, not
   decided here; the page commits to nothing beyond the warning.