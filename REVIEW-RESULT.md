# REVIEW-RESULT - n3 Gemma 4 roadmap: review of 63c8b66cc..HEAD (97b9526ae, 5b53a05cf, 1370e0973)

**VERDICT: MERGE-WITH-NITS**

The diff is 11 added files, all docs/planning + `ref/` copies: `ROADMAP-gemma4.md`,
`REPORT-n3-gemma4.md`, `ref/REPORT-a1-engine-parity.md`, `ref/REPORT-a2-parity-127.md`,
`ref/gemma4/{README.md,gemma4.cpp,gemma4-assistant.cpp,mtmd-gemma4{v,a,uv,ua}.cpp}`.
No code, no build, no test, no serve file is touched, so feature-off behaviour is
byte-identical by construction and the lock/thread/stdout-interleave checks are vacuous
here. Findings are five citation-precision nits, one of them worth fixing before P0/P1
work starts (N1). No correctness bug in the plan content was found; every load-bearing
factual claim I could check against this worktree checks out.

## Findings

- **N1 (nit, worth fixing - seeds a wrong token constant into P1)** - `ROADMAP-gemma4.md:159`
  writes the EOG trio as `<eos>`, `<turn|>`, `<|tool_response|>` (trailing pipe). The ground
  truth it cites (:2907-2911) matches exactly `"<|tool_response>"` - no trailing pipe
  (`ref/upstream-llama.cpp/llama-vocab.cpp:2911`, exact string comparison);
  `ref/gemma4/README.md:29` records it correctly without the pipe. The same line demands
  `end_marker.py` and the sampler's EOG list "carry all three" - carrying the piped spelling
  would silently miss the third stop token. Fix the string.
- **N2 (nit)** - `ROADMAP-gemma4.md:141` cites the `masked_embd_centroids/ordering` fact
  ("exist as optional tensors, the graph does not read them") as bare `(:39-40)`, which by the
  sentence's convention reads as `gemma4.cpp`. The fact lives in
  `ref/gemma4/gemma4-assistant.cpp:39-40` (two `TENSOR_NOT_REQUIRED` create_tensors, never
  read); `gemma4.cpp:39-40` is an unrelated locals block, and `masked_embd` appears nowhere in
  `gemma4.cpp`. Name the file in the cite.
- **N3 (nit)** - `ROADMAP-gemma4.md:129`'s parenthetical "(`nextn_predict_layers` = its layer
  count, usually 1)" is not what the pinned tree does: the assistant's layer count comes from
  the mandatory `<arch>.block_count` key (strata-llama `src/llama-model.cpp:1259`), while
  `nextn_predict_layers` is an optional hparam read separately (`:1261`, `n_layer_nextn` - the
  target-side count; key string at `llama-arch.cpp:223`). A GGUF-convention guess stated as
  fact; per the roadmap's own §0 rule (`ROADMAP-gemma4.md:28-30`) mark it *estimate* / move to
  the P0 metadata dump (open question 3 already asks the same thing).
- **N4 (nit)** - `ROADMAP-gemma4.md:19` credits `ref/upstream-llama.cpp/` with "the newer vocab
  side ... and `models.h`". `models.h` is vendored but carries no Gemma 4 content (no GEMMA4 /
  26B_A4B hits; its README lists it for the GLM delta-net base). What that pin contributes to
  Gemma 4 is `llama-vocab.cpp` (pre-type, BOS override, EOG trio - all verified) and
  `llama-arch.cpp`'s arch-name/KV-key strings; the 30/35/42/60 type map is only
  `ref/gemma4/gemma4.cpp:27-33`.
- **N5 (nit)** - `ROADMAP-gemma4.md:334`: "same class as the a2 RF1 reused-position bug". The
  reused-position bug is real and same-class (Ling L9 review round: RF1 found at `9bc318bd8`,
  fixed at `c1ae221a1` - admit set `a.reused` but not `a.cur_pos`) but it is not an a2 finding:
  `ref/REPORT-a2-parity-127.md` contains no "RF1" (its method section names L5/L6/LF1). The
  analogy stands; the attribution should say the L9/Ling review round.
- **Aside** - `ROADMAP-gemma4.md:131` / `ref/gemma4/README.md:14`: "no K/V tensors ... only wq
  + q-norm" is shorthand - the drafter also loads `wo` and `attn_post_norm`
  (`gemma4-assistant.cpp:59-63`). The K/V-absence claim itself is exact.

## Verified (the claims that carry the roadmap)

- **Diff scope**: `git diff --name-only` = the 11 files above; `serve/`, `engines/`, `src/`,
  `CMakeLists.txt`, `tools/` untouched; `serve/qfn_engine.py` unchanged (generated-file rule
  trivially satisfied). `ref/gemma4` has no CMake hook (grep over `CMakeLists.txt`/`*.cmake`
  is empty) - stays out of the build exactly like the precedent `ref/upstream-llama.cpp`.
- **Provenance, byte-for-byte (`cmp`)**: all six `ref/gemma4` sources equal
  `git show saguaro/hy4:engines/hy4/third_party/strata-llama/<upstream path>`;
  `ref/REPORT-a1-engine-parity.md` equals the `737d44876` blob and
  `ref/REPORT-a2-parity-127.md` the `ea56ad97d` blob (branch-only commits, in-history - the
  plan's "git history included" escape covers it, as the REPORT says at :27-36). Pins check:
  `engines/qfn/third_party/ggml/VERSION.txt` = `3cf03257f219afbe7334045ff7c6a06ac68c627d` =
  strata-llama's `UPSTREAM.md` pin ("byte-identical, no Strata edits" - true per cmp);
  `ref/upstream-llama.cpp/README.md` = `272aad8b984a...`.
- **Line citations re-grepped** (~35 checked, content-exact): `gemma4.cpp` :4-6, :7-9 (shared
  KV tail math), :11, :15, :22-26, :27-33, :42-47, :57-61, :77-83 (wv optional), :93-97,
  :110-111, :134-139, :163-164 (sqrt(n_embd) token-only), :201-205, :245-247 (V=K), :256
  (weight-less V norm), :269-274 (null K/V), :276-281, :282-288 (post-norm before residual),
  :293-308, :316-321 (router on attn_out + 1/sqrt + gate scale), :323-337 (SOFTMAX,
  exp_probs_b=nullptr), :338-344, :345-358, :367-389, :391-395, :409-418 (t_h_nextn), :426-430
  (softcap), :440-498 (PLE, incl. sqrt(n_epl) at :444, 1/sqrt2 at :480), :456-469 (padding-row
  PLE for images); `gemma4-assistant.cpp` :59-63, :111-119, :190-198;
  `mtmd-gemma4v.cpp` :9, :45-73 (half-split NeoX), :101-105, :120-132 (clippable);
  `mtmd-gemma4a.cpp:87` (softcap 50); strata-llama `llama-model.cpp:2251-2253` (two rope
  bases), :2658-2668 (tail reuse -1/-2), :2687-2705 (assistant shares target's n_layer-1/-2),
  `llama-context.cpp:146-150` (ctx_other required), `llama-hparams.h:76-86,103,105`
  (per-class dims, per-layer arrays), `llama-arch.cpp:223,476,559,564,580-581,693-694` (all
  key/tensor-name strings the README quotes); `llama-vocab.cpp:528-536, 637-643, 2110,
  2232-2235, 2651-2657 (BOS forced), 2907-2911`.
- **This-tree anchors, exact**: `ik2_kernels.cu:7704` = `int arch_class() {`;
  `tools/ik2_fit.py:39` = `MIN_CC = 60`; `CMakeLists.txt:1318` = `add_executable(saguaro-ik2`;
  `ik2_main.cu:2108` = GENI F32 image-rows comment; `ik2_main.cu:553-565` = the
  `SAGUARO_IK2_KV_START` elastic-start region (matches a2's cell);
  `src/ling/ling_model.cu:638-647` = `rope_raise()` re-rotation;
  `src/ling/ling_drafting.hpp:1-12` = auto|on|off + first-run measurement; `README.md:80` =
  "each model keeps its own licence"; `include/maya/platform/fatal_trace.hpp` exists; a2 cells
  quoted by §3 (ds4 sm_75 m16n8k32 split, 64 KB smem, `HY4_VISION_F16`, the `new_read=` /
  `read_ms=` "misses") are in `ref/REPORT-a2-parity-127.md`; `docs/SPEEDS.md` Inkling rows
  72.3 (2x T4) / ~71 (9070 XT) and `docs/MODELS.md:40` (18.3 GB; SQ 10.5/14.4/19.4) match §5's
  pack anchors. All named kernels/files (§3) exist: `ik2_pascal.cuh`, `ik2_rdna.inc`,
  `ik2_off.cu`, `ik2_lane.cpp`, `src/prefill/moe_mmq.cu`, `moe_fused_rdna4.cu`,
  `src/kernels/cuda/{exl3,glm_fast}.cu`, `src/kernels/cpu/`, `src/spec/`,
  `src/metal/glm_metal*`, `src/ling/ling_elastic.hpp`, `ref/glm.py`,
  `engines/qfn/tools/vision`, `tools/card_tests/{pause,save_restore,end_marker,elastic_start}.py`.
- **Hygiene**: no secrets in the diff (pattern scan); commit trailers empty (no
  Co-Authored-By / Claude-Session / Assisted-by); three commits map to the plan's steps
  (ref/ ground truth, roadmap, REPORT); `scratch/` working copies stayed untracked; tree clean
  at review start. Out-of-repo paths (`/data/llm/ref/...`) appear in prose only, as
  constraint notes - no added file depends on any path outside the worktree.
- **Plan coverage**: every PLAN element is delivered - attention pattern/norms/RoPE/MoE/PLE/
  drafter/tower (§1), recommended home + kernel carry-over per generation (§2-3), six
  merge-sized phases each with named card tests (§4), memory tables for 1x/2x/4x T4, RX 9070
  XT, P40, M2 Max (§5, honestly marked *estimate*), Gemma ToU README note (§6), risks + open
  questions (§7-8). The deviation (the plan's four reference dirs are off-limits here, so the
  same llama.cpp sources came from `saguaro/hy4` at the identical pin; Basalt/PolyStrata stay
  unaudited as a P0 task) is disclosed in both the REPORT (:27-36) and roadmap §0.
- **Unverifiable from inside the worktree** (not a finding): `REPORT-n3-gemma4.md:23`'s
  `.git/info/exclude:39` pointer - a linked worktree's shared exclude lives outside the
  worktree. The files are tracked and the ref/-with-`-f` precedent exists, so it is moot.

## Tests / GPU

`PLAN-n3-gemma4.md` names no test module (it is explicitly a planning task, "no engine
code"); the coder ran nothing, and nothing runnable exists for a markdown-only diff - same
precedent as the audits now copied into `ref/` (`ref/REPORT-a2-parity-127.md:126`: "the plan
allows grep/read and git only, and names no test modules"). This review likewise ran no test
module (none to name) and touched no GPU; verification above was grep/`git show`/`cmp` only.
The manager's GPU list stands as `REPORT-n3-gemma4.md:48-54 says: none owed by this commit
(it is markdown; no binary exists), and the card tests the phases owe once they execute - P1
`end_marker.py` + T4/9070 XT smokes, P2 `pause.py` both modes / `save_restore.py` /
`elastic_start.py` / 1M-class mem-vs-ctx / paused-vs-control greedy parity, P3 image smokes
(T4, 9070 XT, P40), P4 drafting on/off answer identity + speed + pause-with-drafter.

## Action requested

Merge as-is; before P0 lands, correct the roadmap text for N1 (EOG string), N2 (cite file),
N3 (mark the assistant layer-count key as estimate/P0), N4 (drop or scope the models.h claim),
N5 (attribute RF1 to the L9 round). All five are markdown edits to `ROADMAP-gemma4.md`.

Only this file was written and committed; no code edited, no GPU touched, nothing outside the
worktree read or written.
