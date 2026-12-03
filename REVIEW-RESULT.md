# REVIEW-RESULT - n3b Gemma 4 roadmap second pass (diff c13dfb56..4902e6fae)

MERGE-WITH-NITS

Reviewed `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` against PLAN-n3b-gemma4-refs.md and
REPORT-n3b-gemma4-refs.md. The branch is planning-only (3 commits: 2d4465d7d seeds ref/, 6c4d24942 the
root ROADMAP-gemma4.md, 4902e6fae the report). ~60 of the roadmap's file:line cites were re-read at the
cited lines; the restore, exclude and provenance claims were re-derived. One LOW (a wrong pull-path in
an actionable open question) and six nits; nothing blocks.

## What the brief's structural checks show (all clean)

- Diff shape: 42 files, all A (additions), all markdown or reference sources under `ref/` plus the two
  root markdown files. `git diff c13dfb5..HEAD -- src serve engines tools tests CMakeLists.txt` and the
  code-extension globs outside `ref/` = 0 bytes. So "feature OFF unchanged / byte-identical paths" is
  trivially satisfied (no tracked code touched), the locks/threads/stdout-interleaving checks are N/A,
  and `serve/qfn_engine.py` is untouched - no `extract_qfn_engine.py` run is owed (its source
  `serve/server.py` is not in the diff either).
- Byte-exact restore claim (REPORT:13-15): all 9 blobs at these paths (`ref/gemma4/` incl. its README,
  `ref/REPORT-a1-engine-parity.md`, `ref/REPORT-a2-parity-127.md`) hash-match their 97b9526ae versions
  (blob-hash equality, the stronger form of cmp); 97b9526ae is an ancestor of HEAD.
- Excludes: `git check-ignore -v` shows `ref/` at the shared info/exclude:39 (the REPORT's claim) and
  `REPORT-*.md` at :28; the tracked ref/ and REPORT files were therefore -f-added, the house way (prior
  REVIEW-RESULT commits - X13's  f7460a274 - set that precedent; `REVIEW-RESULT.md` itself is excluded
  at :42 and is -f-added with this review).
- No secrets: diff scan for key/token/password/AWS/GitHub/Slack patterns - nothing. Absolute
  out-of-repo paths appear only as prose in provenance notes (`ref/polystrata/README.md:3`,
  `ref/basalt/README.md:3`, inherited `ref/REPORT-a2-parity-127.md:3-4`), each stating those paths are
  off-limits and were not opened. Nothing was edited inside the seeded trees (READMEs:5-6 say so; the
  files' content is consistent with a fresh vendor drop).
- The REPORT's description of the first-pass errors is true: `ref/ROADMAP-gemma4.md:159` really wrote
  `<|tool_response|>` with the pipe, and its 1.6 heading (:111) really called PLE "the genuinely new
  piece" that this pass demotes.
- Tests: the plan names no test modules (markdown-only pass, "No engine code, no GPUs, no downloads")
  and the REPORT says none ran - consistent; nothing for a reviewer to run either. The a2 parity table
  (`ref/REPORT-a2-parity-127.md:21`) does carry exactly the columns section 2A's "lacks" table cites.

## LOW (fix before P1's kernel plan freezes - one wrong pull-path)

1. The n4-snapshot pull target is misnamed. `ref/polystrata/README.md:17-19` says the not-seeded kernel
   sources are "`strata/poly/kernels.hpp`, `native_mmvq.hpp`" and ROADMAP-gemma4.md:550-552 (open
   question 7) directs P0/P1 to "pull its `strata/poly/kernels.hpp` / Turing int8 TC rows from the n4
   branch's larger snapshot". In that branch (saguaro/q1-n4-polystrata-models exists; its
   `ref/polystrata/` snapshot is 82 files) there is no `kernels.hpp` and no `native_mmvq.hpp` under
   `ref/polystrata/` at all: the snapshot's kernel sources are `engine/src/poly/kernels.cu`,
   `kernels_dsv4.cu`, `mmq.cu`, `mmq_nvfp4*.cu`, `mmq_own.cu`, `fattn.cu`, `fattn_mma*.cuh`,
   `inkling2_kernels.hpp` (+ the `hip_*.cuh` set), and `native_mmvq.hpp` is OUR tree's file
   (`include/maya/kernels/native_mmvq.hpp`, `engines/qfn/include/strata/kernels/native_mmvq.hpp`) - not
   PolyStrata's. (`gemm_iq_i8_turing` itself is real: the seeded `engine.hpp:148` names it in the
   opt-in flag's comment - default off on Turing - and it appears in n4's `engine.hpp`/`inkling2.cpp`,
   so ROADMAP-gemma4.md:370-372's "not in the seed's five files" (meaning: implementations) holds.)
   The rest of the README's "Not seeded" list checks out (the other eight architecture files,
   docs/BACKENDS.md, AMD_HIP.md, DETAILS.md, MODELS.md, release notes). Point the README line and open
   question 7 at the real snapshot names.

## Nits (documentation accuracy; all verified against the cited files)

2. ROADMAP-gemma4.md:482 cites `docs/SPEEDS.md:8` for "Inkling 26B-class 72.3 / 1,456 at UD-Q4_K_XL"
   on 2x T4 - that cell is on SPEEDS.md:9 (the "2x Tesla T4" row; :8 is the 4x T4 row). The 2A mention
   of the same numbers (:297) cites SPEEDS.md with no line and is fine.
3. ROADMAP-gemma4.md:88-89 cites `ref/basalt/gemma4.md:36` for "the first quarter of the pairs turn" -
   that quote is on :37 (:36 holds the window-1,024 half of the same cite, which is correct).
4. ROADMAP-gemma4.md:186-187 cites `ref/basalt/gemma4/pack.hpp:15-20,78` for the drafter's
   `gemma4.assistant.*` keys. The struct is pack.hpp:15-20 (verified), but the key parsing is
   `ref/basalt/gemma4/pack.cpp:70-78` (`assistant.block_count` ... `assistant.draft_tokens`,
   `assistant.attention.sliding_window_pattern`); pack.hpp:78 is the open_pack doc comment.
5. ROADMAP-gemma4.md:142 claims per-layer `n_expert_used_arr` beside the per-layer `n_ff_exp_arr`. The
   array half is only evidenced for `n_ff_exp_arr` (ref/gemma4/gemma4.cpp:14; `n_expert_used` is used
   as a scalar at :329 and no `n_expert_used_arr` appears in any seeded tree). Carried over verbatim
   from the first pass (ref/ROADMAP-gemma4.md:102), so it predates this diff, but the section-0
   cite-or-mark-estimate rule still makes it an uncited structural claim - mark it or add it to P0's
   key checklist (open question 1).
6. ROADMAP-gemma4.md:178 cites a bare "(llama-context.cpp:146-149)" for `ctx_other`. The content is
   real (verified via `git show saguaro/hy4:engines/hy4/third_party/strata-llama/src/llama-context.cpp`
   - the Gemma4Assistant-requires-ctx_other throw) but that file is not in any seeded `ref/` tree; the
   cite should name the tree the way :61 does ("strata-llama `src/llama-model.cpp:2658-2668`" - also
   verified via git show).
7. Wording in commit 2d4465d7d and REPORT:13: "the nine llama.cpp gemma4 files" - `ref/gemma4/` holds
   six llama.cpp files plus our provenance README; nine is the total of restored blobs counting the two
   parity audits. Harmless, but the count matches blobs, not llama.cpp files.

## Citations verified correct (spot list)

Ground truth (ref/gemma4/gemma4.cpp): is_swa pattern :4-6, unscaled attention :11, SWA_ONLY bidirectional
+ always-causal E2B/E4B comment :22-26, size switch :27-33, PLE iff :57-61/:134-139/:440, wv-optional
V=K :77-83/:245-247, per-class rope_freqs :93-97/:201-205, ffn_gate_inp presence :110-111, embeddings
x sqrt(n_embd) with the image-row exception :163-164, V weight-less RMS norm :256, shared-KV reuse
:269-274, nextn-masked keep-all-rows :276-281/:416-418, post-attn norm before residual :282-288, dense
MLP beside experts :293-308/:338-344, router on attn_out with the scale chain :316-321, SOFTMAX +
exp_probs_b=nullptr :323-337, dense branch :345-358, layer out_scale :391-395, t_h_nextn :409-414,
softcap tanh :426-430. Assistant: no K/V :59-63, masked-embd optional tensors :39-40 (the roadmap's
":39-40" resolves to the assistant file correctly), concat-in :111-119, h-out :190-198. mtmd-gemma4v:
half-split NeoX :45-73, clippable linear :120-132, scale_bias 2,-1 :9. Basalt: key-name split
pack.cpp:50-53, k_eq_v :55, bools :56, partial rotary :60, window/softcap non-zero :85-86, 280 cells
:112; rope bases 1e6/1e4 pack.hpp:26, rot math :43, DrafterGeometry :15-20; session.cpp:543-544
last-of-each-kind; adapter.cpp:19-21 no-pre-tokenizer; vision.hpp:3-6 tokens + unscaled rows;
kernels_parity.cpp:394-396 the 256/512-head fixtures; the whole gemma4.md page cited (:3 Apache-2.0,
:13-17 sizes, :19-26 scales, :28-30 12B text-only, :36-38/:41-45 k_eq_v/MLP, :47-54 drafter+vision,
:83 262,144, :84-99 fit table numbers all match ROADMAP section 5, :104-109 chat, :113-115 cells,
:127-131 Blackwell rows). PolyStrata: floor :16, key names :49-50, softcap :58-59/:876, 256-cap :73,
k==v :75, int8 head-shape rule :80-88, refusals :89-92, of-binding :112-113/:137-157, rope_freqs
:184/:215-217, out_scale :185-189/:224-227, gate_inp :229, rscale :231, down scales :237-243, refused
gate/up scales :245-246; engine.hpp :53-58/:76/:77-88/:111/:114-115/:126-129/:157/:160-162/:277-278/
:326-335/:358-362/:389-406/:405; its gemma4.md speed/requirements/file rows. Vocab (ref/upstream-
llama.cpp/llama-vocab.cpp): :528-536, :637-643, :2149, :2232-2235, :2651-2657, and the EOG trio exactly
at :2909-2911 - the pass's correction of the first pass's trailing-pipe trio is right. In-tree anchors
the report re-verified are all exact: CMakeLists.txt:1271 (saguaro-ik2 comment; the block was at :1318
on the n3 base, e.g. add_executable at c13dfb5:CMakeLists.txt:1318), ik2_main.cu:564-573 and :2108,
ik2_kernels.cu:7704 (arch_class), tools/ik2_fit.py:39 (MIN_CC 60), ling_model.cu:639-656 (re-rotate),
ling_drafting.hpp:1-12, README.md:80, ggml pin 3cf03257f219... (VERSION.txt), docs/MODELS.md:40
(SQ-10/15/20 = 10.5/14.4/19.4, UD-Q4_K_XL 18.3 GB).

## Left to the manager (GPU / outside this worktree) - as the ROADMAP/REPORT already list

- P0's metadata read of a public Gemma 4 GGUF (weights NOT downloaded) - a download step, forbidden in
  this worktree; it settles open questions 1-4 and the LOW/nit 4 key names.
- Per-phase card tests: P1 smoke bench on 1x T4 + RX 9070 XT + `end_marker.py`; P2 `pause.py` both
  modes, `save_restore.py`, `elastic_start.py`, greedy paused-vs-control, mem-vs-ctx at 1M; P3 image
  smokes + image slot tests on one T4, one 9070 XT, P40; P4 drafting-on/off greedy identity + speedup
  rows + pause with drafter; P5 optional rows.
- Optional: a strata-poly build run on a T4-class card (PolyStrata's page has no T4 row) to anchor the
  ported kernels before P1.
- The n4-snapshot kernel pull (open question 7) - doable in-tree from
  saguaro/q1-n4-polystrata-models, but with the corrected file names from finding 1.

Nothing was built, run or touched outside this worktree during this review; no GPU was used (the plan
names no test modules; scratch files under scratch/, gitignored).
