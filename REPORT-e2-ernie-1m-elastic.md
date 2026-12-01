# E2 (1.2.6) - ERNIE-5.5 to 1M context with elastic memory, on e1's branch

Plan: `PLAN-e2-ernie-1m-elastic.md`. Branch: `saguaro/q1-e2-ernie-1m-elastic`, base E1's tip
(`d11115314`, the MERGE-WITH-NITS review of `saguaro/q1-e1-ernie55`). House rule applied: the
ernie path's caches join `DS4_ELASTIC_CONV` - the existing pool, take-from-experts and
give-back, no second mechanism - and the setup offers 1M where its RoPE allows.

## 1. What the path allocated by --max-context, and its RoPE (step 1, `4ca254476`)

Read off the tree (docs/ERNIE55.md section 4 holds the write-up):

- **Per MLA layer (7, 14, ..., 42), at load, outside any pool**: `m_cache` =
  (max_context+64) rows x (kv_lora 512 + rope 64) and `m_ik` = (max_context+64) x ix_hd 128,
  FP16 (`ds4_model.cu:24442-24443`, `dalloc` into `d.caches`) - 1408 B a layer a position,
  **8448 B a position over the six: ~8.9 GB at 1M before a word is read**. This is E1's
  section 4 note; it is the whole of what 1M cost the ernie path.
- **The compressed layers' rows were NOT elastic either**: `el_layers_ok()` demanded every
  layer be a one-GPU `kFmtMXFP4` GGUF layer, and ERNIE's expert-less dense layer 0
  (`first_k_dense_replace`, `lay.fmt` 0) said no - so `el_open()` returned null by default
  and even the 37 sources' `ckv`/`ik` (E1's report had assumed them pooled) were allocated
  whole. IQ experts do pass the clause (`expert_layout_mx` keeps `lay.fmt` kFmtMXFP4 with a
  `gg_type`, :3729/:3782).
- Window/chunk-sized, context-independent, unchanged: the rings (`g.win x win_rb`), the
  compressor groups, the 64-float `freqs_win/comp/mla` tables (`rope_freqs` takes the
  position at the kernel: nothing caps a position count), `e_sel` at kErnieSel a row,
  `topk_stride` at ix_topk, host staging (`h_ckv/h_ik` kWin, `x_stage` chunk), the kept
  slots (`slot_bytes`, sized by `pos` at save; the session's MLA section is E1's trio), and
  the suffix drafter, which has grown with the history since 1.2.5.
- **Attention-score slabs, still context-stride (deliberately)**: `d.scores` = 16 rows x
  (max_context+64) F32 and the chunk path's `c.scores` = AI x (max_context+64) with AI
  shrinking as the context grows (`:6006`), plus the candidate-mask rows `d.bm`/`c.bm`.
  These are V4.1's own figures (the indexer scores every candidate with one row a position),
  and their 32K->1M deltas land inside the rule mem_vs_ctx judges by, max(2%, 256 MiB);
  step 2 cut the part that was pure waste (`bm_stride` for packs without a candidate
  source, which nothing ever writes: ~45 MB at 1M).
- **RoPE / trained context, from the GGUF metadata the code reads** (`pack_ernie55.py:138-141`
  wrote them; `ds4_model.cu:607,611-613` reads): the 37 compressed layers run DeepSeek's
  YaRN ramp - `compress_rope_theta` x `rope_scaling.factor` / `.beta_fast` / `.beta_slow` /
  `.original_max_position_embeddings` (`rope_freqs` :642-660, `freqs_comp` :4171) - so past
  the model's trained length they scale positions the way QFN's elastic YaRN does, within
  the factor the card carries. The six MLA layers and the indexer run **plain RoPE at
  `rope_theta`, factor 1.0** (`:4173` "plain RoPE at rope_theta, no YaRN - vLLM-ERNIE's
  mla_rope_parameters"; `ref_ernie55.py:251-254`). The model's own reach is its config's
  `max_position_embeddings` - not in the repo (it lives in the GGUF's embedded config.json);
  upstream measured and shipped 128K (`ed83c7f91`, the 128K rows in docs/ERNIE55.md).

## 2. Elastic MLA caches + the 1M offer (step 2, `a1ddf92f8`, `fe3517954`)

Engine (`src/ds4/ds4_model.cu`):

- `mla_cache_alloc(Dev&, Layer&, err, whole)`: with the pool open, each MLA layer's
  `m_cache`/`m_ik` become conversation 0's `Pool::add` reservations (ratio 1, row 1152 B /
  256 B, max_rows max_context+64; `mla_cache_alloc` :24418, `load_layer_ernie`'s else-branch
  :24474) - the same granules, the same `el_cover` that backs every
  buffer of a conversation before a step writes it (model guards :22686/:23397, chunk
  path included), the same take-from-expert-slots (`DS4_ELASTIC_TAKE`, room =
  whole-context bytes past the pool budget as computed in `el_fill`) and the same give-back
  at request end. `slot_load`'s `el_cover(sq_bound, n_pos)` (:11997) already backs the whole
  conversation, so the kept-slot MLA save/restore (E1's `mla_slot`) rides along untouched.
  Without the pool (HIP - no VMM; a card whose tail cannot lend with the default env;
  `DS4_ELASTIC_CONV=0`): the whole-context buffers exactly as before, and the
  no-lendable-tail fallback (:5389) now re-allocates the MLA caches beside the srcs' rows
  after `el.reset()` (it previously handled only ckv/ik; leaving reservations dangling was
  not possible only because the pool never opened for ERNIE - that is fixed too).
  `load_dense` runs a thread per device, so `Pool::add` from `mla_cache_alloc` holds a new
  `el_add_mu` (the srcs add in a serial section; this one cannot).
- `el_layers_ok` and `el_take_refusal` skip expert-less layers: a dense layer has no slots
  to move and must not veto the pool for the model. (V4.1 packs have none, so the clause
  changes nothing for them; it is what lets ERNIE open the pool by default at all.)
- `bm_stride()`: 64 B a row where the pack names no candidate source (ERNIE's
  `candidate_source_layer_id` -1: `d.bm`/`c.bm` are only written under `cand_src`/
  `uses_cand`, :20372/:23803); candidate-source packs keep the context-wide mask.
- The `dense_bytes` MLA estimate (:4637) stays: it sizes the whole-context fallback, the
  ERNIE path is one-GPU-a-layer (`ernie_supported`), and with the pool open the split moves
  nothing anyway. Its stale "indexer's F32 keys" comment now says FP16 and why.
- `--parallel` stays refused for ERNIE (`ernie_supported`), which is why the reservations
  are conversation 0's own; if the path ever takes seqs>1, the MLA rows need SeqState
  entries like ckv/ik - said in the code comment.

Setup, pack, docs (`saguaro.py`, `tools/ds4/pack_ernie55.py`, `serve/models.py`,
`docs/ERNIE55.md`, `docs/MODELS.md`, `CHANGELOG.md`):

- `ERNIE_CONTEXTS = [32768 ... 1048576]` like `DS4_CONTEXTS` (default stays 32K); the
  comment that said "stops at 128K for now" is gone; past 128K the setup's context line
  says plainly what it is (elastic caches take the experts' room as a conversation grows;
  past the measured 128K, extrapolation, docs/ERNIE55.md). `ernie_recommended_context` /
  `ernie_kv_gb` keep the same fit rule, reworded as the worst case of a FULL conversation
  rather than a load-time carve.
- `pack_ernie55.py` writes `max_position_embeddings` (the HF config's own, 0 if absent)
  into ds4.txt - `serve/models.py:trained_context_ds4` already reads that key, so the
  Models page's Context slider gets ERNIE's trained reach and says plainly which offered
  sizes sit past it; absent key = the slider's fallback range, the setup menu unaffected.
- `serve/models.py`'s own `ERNIE_CONTEXTS` copy (the Models page's menu) now aliases
  `DS4_CONTEXTS` with the elastic note.
- docs/ERNIE55.md: section 2's 128K bullet replaced by "Contexts up to 1M on elastic
  caches" + the card-test bullet (section 3), section 4 is step 1's; MODELS.md's row says
  "up to a 1M context on elastic caches, upstream measured to 128K"; the CHANGELOG's
  ERNIE block gained the elastic sentence (and its broken `](MODELS.md)` link - E1's,
  inside this very block - now resolves, see step 3).

## 3. The mem_vs_ctx check, the build, the HIP check, the tests (step 3, `324d70a05`)

- **tools/mem_vs_ctx.py's ERNIE check** (the manager's card test): the checker is
  config-driven, so the ERNIE entry is the invocation
  `python3 tools/mem_vs_ctx.py saguaro-ernie55.json --contexts 32768,1048576` - added to
  the docstring's examples and the engine-line table, which now says the MLA rows join the
  pool so the "a shared pool of Y MB" placement figure (which must not move between the
  contexts) covers ERNIE too. It cannot run here: it starts a server and loads a model.
- **CUDA sm_75: `saguaro-ds4` built clean.** `scratch/c-sm75-e2` (new dir, as the E1
  review asked), `cmake -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/
  cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release` (CUDA targets
  are OFF unless named; the first configure without it silently skipped maya-ds4 - caught
  by the failed `ninja` target, not by luck), `ninja maya-ds4`: 105/105, `ds4_model.cu`
  compiled with **zero diagnostics** and `scratch/c-sm75-e2/saguaro-ds4` linked (53 MB);
  all warnings in the log are the dependency libs' pre-existing #177-D.
  Logs: `scratch/fix/e2-configure.log`, `scratch/fix/e2-build.log`. Nothing was executed.
- **HIP syntax check: rc=0.** hipcc/ROCm are not here, so as in E1: `src/ds4/ds4_ernie_rx.cu`
  parsed with `g++ -fsyntax-only` under the build script's own defines (`MAYA_USE_HIP`,
  `MAYA_DS4_IQ_ONLY`) through the real `include/maya/hip_compat` layer over a
  host-declarations stub of `hip/hip_runtime.h` (rebuilt from scratch here:
  `scratch/hipstub` + `scratch/fix/hip_syntax_check.sh`). My engine changes are
  HIP-neutral by construction (the HIP `Pool` stub refuses at `init`, so `mla_cache_alloc`
  takes the whole-buffer path), but the engine-wide HIP compile of the changed
  `ds4_model.cu` stays a ROCm box's work - the manager's.
- **CPU tests, one at a time, after every commit** (the plan's set plus the modules that
  cover the files this step touched):
  - `serve.test_ernie55` (`-m unittest`): **8 OK**
  - `serve.test_server`: **213 OK** (re-run once more after the `serve/models.py` change: 213 OK)
  - `tools.test_mem_vs_ctx`: **43 OK**
  - `tools.test_ds4_pack`: **8 OK**
  - `tools.test_config_names`: **22 OK**
  - `tools.test_docs_new_engines`: 7 run, **3 fail - all three pre-existing at `d11115314`**
    (README wording about Inkling/Hy4 that E2 never touches, verified with
    `git show d11115314:README.md`); its 4th failure WAS about this branch - the E1
    CHANGELOG line's broken `](MODELS.md)` link, in the very ERNIE block step 2 edits -
    fixed in the step-3 commit, that check passes now.
  - `ds4_iq_host_test` (built in c-sm75-e2): **ALL OK (0 failed)**
  - `ds4_cpu_prepare_stub_test`: **OK**
  - `tools/saguaro/extract_qfn_engine.py` re-run: `serve/qfn_engine.py` **byte-identical**
    (nothing under engines/ was touched).
  - py_compile over `saguaro.py`, `tools/ds4/pack_ernie55.py`, `tools/mem_vs_ctx.py`,
    `serve/models.py`: clean.
- **No GPU anything was run**: no engine, no server, no nvidia-smi, no test binary that
  needs a device. `ds4_gguf_test` stays unbuilt-by-intent for the card (it compiles
  device sources; E1: CMakeLists.txt:756-758).

## 4. For the manager's card run (the tests this fence could not do)

1. **`python3 tools/mem_vs_ctx.py saguaro-ernie55.json --contexts 32768,1048576`** - the
   plan's check: RSS / pinned / GPU used equal at the load within max(2%, 256 MiB) (the
   score slabs' ~180 MB of legit context-stride sits under the 256 MiB floor), and the
   "a shared pool of Y MB" line equal. If the run prints "elastic KV: no card's expert
   tail can give the pool granules ... caches allocated whole" the check FAILS by design
   at 1M - on a card that streams ERNIE's experts there is a lending tail (same as V4.1),
   so the line should instead be the elastic one; the needle is which, and the log names
   the reason if not.
2. A 1M-context ERNIE start on the 12 GB card: `--max-context 1048576`, READY line and
   VRAM used equal to the 32K start's; then a long conversation (past 256 MB of rows): the
   "elastic conversation N takes X MB" / "CUDA0 experts give X MB to the conversations"
   lines, a give-back after the request ends (`SAGUARO_DS4_SLOT_KEEP` on: a kept
   conversation resumes its MLA rows, and `seq_release` returns them).
3. Quality: the needle at 1M and at 128K beside it (docs/ERNIE55.md section 5's shape, one
   order further out) - this is the first plain-RoPE-past-trained-length run the MLA layers
   ever get, and the pack's YaRN factor is whatever the card in the GGUF says; the report
   line is expected to be "answers degrade past ~128K, unmeasured", and only the card can
   say where it actually breaks.
4. `ds4_gguf_test` (GPU), and the engine-wide HIP build + the hipcc device pass of the
   three rx objects (`HIP_ARCH=... tools/ds4/build_ernie_rx.sh`) - both inherited from E1's
   list; the DS4_ERNIE_RX side-card path is untouched by E2 (no rx change), but its host
   side shares the new `load_layer_ernie` lines.

## 5. Open questions

- **ERNIE-5.5-Flash-Preview's real trained reach and YaRN factor** are in the model's
  config.json, not in this repo (the packer reads them at pack time; no downloads here).
  `max_position_embeddings` now lands in ds4.txt and the slider honours it; if the preview
  ships without that key the slider stays in its fallback range while the setup menu offers
  1M - said plainly, but the manager's card run is the first place the numbers are seen.
- `CONTEXT_TESTED["ds4"] = 1048576` (serve/models.py) is per engine, not per model: the
  dashboard's "tested" wording will read 1M for ERNIE too, where 128K is what was measured.
  ERNIE could get its own kind or a per-model cap; left as found (UI wording, no behaviour).
- The score slabs stay context-stride (V4.1's shape, inside the checker's tolerance). If
  the rule ever tightens to "no context-sized VRAM at all", they are the next item on BOTH
  paths - key-batched ix_score/topk would do it - deliberately out of this plan's scope.
- E1's round-2 NITs about test run-shapes stand unchanged; the kIqActSitu CPU branch is
  still untested host-side (no test builds it; nothing in E2 changes that).

Files changed: `src/ds4/ds4_model.cu`, `saguaro.py`, `tools/ds4/pack_ernie55.py`,
`serve/models.py`, `tools/mem_vs_ctx.py`, `docs/ERNIE55.md`, `docs/MODELS.md`,
`CHANGELOG.md`. Commits: `4ca254476` (step 1), `a1ddf92f8` + `fe3517954` (step 2),
`324d70a05` (step 3).
