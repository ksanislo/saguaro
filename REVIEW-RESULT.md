# REVIEW-RESULT - K2 accuracy-vs-llama.cpp tooling (re-review, 5b832cb..1b148ee)

MERGE-WITH-NITS

Re-reviewed `git diff 5b832cbf..HEAD` (HEAD `1b148eea4`) against PLAN-k2-accuracy-vs-llamacpp.md,
REPORT-k2-accuracy-vs-llamacpp.md and FIX-REPORT.md. This is the second pass: the first review
(`2de704dcb`, verdict FIX-FIRST) found 2 blockers + 1 High + 2 Medium + 6 nits, all addressed by the
eleven fix commits `283cb22b1`..`12b7a2eee`. I re-verified every one of those fixes in the final code,
re-checked the clean items, and ran the plan's one CPU test module. Commands run here (CPU only, inside
the worktree): `tools/accuracy/test_vs_llamacpp.py` -> **29/29 OK** (the wired build emitted a real set:
2400/16992 tokens, 1053 scored windows each, short_read 1061), plus read-only greps/reads of the engine
sources, docs/SETTINGS.md, docs/DIVERGENCE.md, tools/qfn/kl.py and tools/card_tests/ds4_w4a8_kl.py. No GPU
touched, no engine, no llama-perplexity, no nvidia-smi, no path outside the worktree read by me (the test
module's BuildWired patches TOK_DIR to a fake tokenizer under scratch/). No code edited; REVIEW-RESULT.md
is the only file written. The diff is five new files and nothing existing (`git diff --name-status` shows
A for all five), so the card day's `build`/`ref`/`run` are the first real executions - they are listed for
the manager at the end.

## Previous findings - all fixed, each re-verified in the final code

- **Blocker 1 - build refused its own source set (server.py 1-320 carried its `<|` markers).** FIXED.
  `fixed_set_sources` (vs_llamacpp.py:324-356) now slices `serve/server.py` 1-282 + 286-320, skipping the
  IM_END / IMAGE_PAD / VISION_START constants (server.py:283-285 - I read them; they are the three markers).
  The `<|` guard (cmd_build, vs_llamacpp.py:378-382) is wired to `test_fixed_sources_stay_marker_free`
  (test_vs_llamacpp.py:334-339), which passes. I independently confirmed no `<|` in the other three slices
  either: verify.cpp (whole file), qsa_select.cu, prefill.cpp - grep found none in any of them. `BuildWired`
  (test:387-423) now drives `cmd_build` end to end and asserts set.json + the rendered text + a marker-free
  scored tail; it passes, so build reaches the write.
- **Blocker 2 - text_ids raised on the markers build renders by design.** FIXED. The guard is now tail-only
  (vs_llamacpp.py:300-302): a marker in the scored tail would move `turn_at`, a marker in the head is the
  template's own and `kl.cuts` tolerates it (its `turn_at` is the LAST im_start, kl.py:124). Pinned by
  `test_text_ids_guard_only_for_the_tail` (test:351-365, both directions) and `test_text_ids_shape`
  (test:341-349, exactly 2 IM_START / 1 IM_END in the render); both pass.
- **Bonus (the fix pass found it) - build's short_read was hardcoded tail+8.** FIXED. vs_llamacpp.py:398-399
  now derives short_read from the largest actual windowed span + 8 - byte-for-byte kl.py's own build formula
  (kl.py:153). `BuildWired` passes and reports short_read 1061 with a valid split (the check at
  vs_llamacpp.py:403-411 would have refused a too-small value).
- **High 3 - compare materialised the whole reference (float64 + PyLists) -> OOM on the 16K text.** FIXED.
  `read_ref_logits` now returns a lazy `RefRows` over a float32 memmap (vs_llamacpp.py:428-464, :539): a row's
  log-softmax is computed on demand (`__getitem__`, one row ~2 MB), `.top1` is one chunked numpy argmax pass
  (:452-464), `rows_flat` is counted chunked (:530-538), and the sniff reads the 16-byte header with `struct`
  (:488-489) instead of viewing the whole array. `cmd_compare` uses `rows_ref.top1` (:812). The whole
  reference is never held as float64 + Python lists; only the ~1k scored rows per prompt are log-softmaxed.
  The round-trip / ambiguous-header tests index `got[j]` and `len(got)` and pass.
- **Medium 4 - the header sniff could not tell (rows,vocab) from (vocab,rows) for real sizes.** FIXED.
  `read_ref_logits` takes `max_token_id` - the set's largest token id, a lower bound on the vocabulary - and
  keeps only orientations whose vocab axis clears it (vs_llamacpp.py:506-524); several fitting -> loud
  refusal naming the candidates (:519-523), none -> refusal (:515-518). `set_max_token_id` (:542-546) is
  passed by both `cmd_ref` (:587) and `cmd_compare` (:781). `test_ambiguous_header_needs_vocab_floor`
  (test:219-241) pins all four cases (no floor / floor below both / floor between / floor above) and the
  right-way-round read; it passes.
- **Medium 5 - four suspects' switches attributed to docs/SETTINGS.md though they are not there.** FIXED.
  The module docstring (vs_llamacpp.py:36-39) and the ARMS comment (:86-90) now say which switches are in
  SETTINGS.md and which are engine-source-only, and each affected arm's "why" cites its switch's file:line.
  I verified every citation against the sources: SAGUARO_SELECT_SIMT qsa_select.cu:2075 (and =2 at :2121),
  SAGUARO_SELECT_OLD prefill.cpp:4062-4063, SAGUARO_GDN_CHUNKED prefill/kernels.cu:879/2770,
  SAGUARO_GDN_CHUNKED_SM75 kernels.cu:2771-2772, SAGUARO_KV_ROT / SAGUARO_KV_INT8_ROT generate.cpp:3775/4330
  - all present at the cited lines. And I confirmed the SETTINGS.md side of the claim: it carries
  SAGUARO_SELECT_SM75 (:2305), `--pcie-frac` (:2362), `--pool-workers` (:2363) and lacks all five
  engine-specific ones. (One cosmetic nuance - nit 1 below.)
- **Nits 6-11** - all fixed: 6 `cmd_compare_shapes` appends `a.llama_arg` (vs_llamacpp.py:636); 7 the dead
  `read_logpos` is gone (grep: no match; cmd_compare reads run dirs through `QK.read_run`, :801); 8
  `--ref-offset` sets `agree = None` (:815) and the `--json` write passes `allow_nan=False` (:848), so no
  bare NaN can be emitted; 9 `align`'s upper bound is `max(sag_rows)` (:231), pinned by
  `test_max_pos_shift_is_feasible` (test:145-155); 10 prompts in the set but absent from a run are collected
  and printed as "not in this run, skipped" before the ALL line (:804, :839-840); 11 the unguarded
  whole-array `view("<u8")` is gone and a non-word size is a clean SystemExit (:484-486), pinned by
  `test_odd_size_clean_refusal` (test:204-217).

## Low / nits (non-blocking)

1. **Cosmetic wording - vs_llamacpp.py:38.** The docstring says SAGUARO_SELECT_SIMT / _SELECT_OLD /
   _GDN_CHUNKED(_SM75) / _KV_ROT "live only in the sources". True for four of them, but
   `SAGUARO_GDN_CHUNKED_SM75` is also documented in docs/DIVERGENCE.md:539 (switch + default), so "only in
   the sources" overstates for that one. The arm citations themselves are correct (kernels.cu:2771, verified);
   only the umbrella phrase is imprecise. A one-word tightening ("not in SETTINGS.md" for "live only in the
   sources") would make it exact. The env var is still *defined* only in source, so this is readability, not
   a wrong pointer.
2. **Test coverage - the two card-day integration paths have no committed test.** `cmd_compare` and
   `run_arm`'s namespace-into-`QK.cmd_run` wiring are exercised only by the author's scratch smoke runs
   (under scratch/, gitignored, not committed). The pure pieces are unit-tested (score_prompt, row_stats,
   align, summarize, read_ref_logits, override_args) and `cmd_build` is now wired (BuildWired), and I verified
   the wiring is correct by reading: `run_arm` (vs_llamacpp.py:723-725) supplies exactly the attributes
   `cmd_run` reads (config/set/out/env/arg/dry_run/pid_file/only/greedy/greedy_only - kl.py:182-261, with
   only=None/greedy=0/greedy_only=False meaning no filtering), the arm args land last after FIXED
   (kl.py:178,202 -> last-copy-wins, as claimed), and `read_run`'s `(meta, {name:(m, first)})` shape
   (kl.py:305-306) matches cmd_compare's `runs[name][0]` (:810). So this is a regression-protection
   suggestion, not a defect: a committed `compare` over a tiny fixture and a `run --dry-run` would lock the
   integration in.

## Checked and fine (re-verified this pass)

- **Feature OFF byte-identical**: the diff adds five files and modifies none (`git diff --name-status
  5b832cb..HEAD` = A x5). No existing module, engine, serve or tool file is touched, so existing behaviour
  is unchanged by construction; the tool is opt-in.
- **Generated file rule**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the diff -
  not implicated, nothing to regenerate.
- **Locks / threads / stdout**: vs_llamacpp.py imports no threading and takes no lock. `cmd_ref` /
  `ref-vs --exec` capture subprocess output (`capture_output=True`, :599, :639) so nothing interleaves;
  dry runs only print. `run_arm` delegates to kl.py's existing runner, whose engine-reader thread (kl.py:213)
  is pre-existing, not added here.
- **KL math**: `kl_ref_topk` (vs_llamacpp.py:163-189) implements the ds4_w4a8_kl.py coarsening - the -100
  clamp (:179,184), the shared-bucket loop with the p,q>0 guard (:181-186 == ds4_w4a8_kl.py:98-101), the
  one-sided rest drop (`if rest_r > 0 and rest_s > 0`, :187 == ds4_w4a8_kl.py:102) and the never-negative
  clamp (:189) - so it is a lower bound on the true KL, as documented. The fix commits did not touch it, and
  `test_negative_never_and_lower_bound` / `test_one_sided_rest_dropped_and_clamped` / `test_both_rest_buckets`
  pin it.
- **Arm wiring / last-copy-wins**: engine_cmd puts FIXED after the config's args (kl.py:178) and cmd_run
  appends `a.arg` last (kl.py:202), so an arm's `--kv` / `--pcie-frac` beats both the config's and FIXED's
  pinned `--pcie-frac 0` (kl.py:22) - the engine's else-if arg loop re-reads each flag, last copy wins. The
  repack arms override `--pack` in cfg["args"] (vs_llamacpp.py:708) and run iq_pack with real flags
  (--gguf/--out/--skip-experts/--compat-bf16). qsa-dense's no-switch note matches qsa_parity.cpp's --qsa-dense.
- **Paths / secrets**: no secrets in the diff (env-var names only, values 0/1/2). The two repo-external paths
  are the ones the plan names and no CPU mode I could run reads: `LLAMA_BIN` default
  /data/llm/llama.cpp-latest/build/bin (vs_llamacpp.py:79, only used to *print* the llama-perplexity command
  unless `--exec`) and kl.py's `TOK_DIR` (kl.py:17, read by `build` only, `QFN_TOKENIZER` to move). Every
  build source read is repo-local (verify.cpp / prefill.cpp / qsa_select.cu / server.py / SETTINGS.md).
- **Tests exercise the change**: 29/29 OK on the plan's module, including the wired build (blockers 1-2 +
  short_read), the header sniff (both orders, ambiguous-refusal, odd-size), the alignment (BOS shift, max-pos
  feasibility), the coverage floor, the arms and `override_args`. GitHub #1's numbers in the docstring
  (KLD 0.018 / 94.6 %, PPL 3.245) match ref/issue1-quality.md.

## GPU / card-box runs left to the manager (not run here, by design)

No GPU code needs building - the diff is pure Python. The REPORT/FIX-REPORT card list stands, with build
first now that it is wired:

1. `build --out <dir>` on a box with the pack installed (CPU, but reads the tokenizer; `QFN_TOKENIZER` to
   move). BuildWired proves the pipeline; the tokenizer-box run is the real check.
2. `ref --set <dir> --out <refdir> --gguf <Q8_0 shard 1> --exec` - llama-perplexity on a card
   (`--llama-bin` defaults to /data/llm/llama.cpp-latest/build/bin, `-ngl 999`, `-c 20480`).
3. `ref-vs --gguf <Q4_K_M shard 1> --exec` - the llama.cpp-vs-llama.cpp row of the issue's table (now honours
   `--llama-arg`).
4. `run --config <setup config>` (base arm) and `attribution --config ... --dry-run` first, then without
   `--dry-run` - 10 engine loads; `compare` afterwards is CPU. compare's memory is fixed (High 3) and the
   header sniff disambiguates rows/vocab by the run's max token id (Medium 4), so a transposed read is
   refused rather than scored.
5. On the P40 box (sm_61): `select-sm75` and `gdn-hilo` are sm_75+ switches (no-ops there, the engine says
   so); `select-old`, `select-simt`, `kv-*`, `cpu-off` and the repack arms are the applicable ones.

The six REPORT open questions still stand (llama.cpp arch support for qwen4exp; the base-file header order -
now handled by the vocab-floor sniff, which refuses loudly when it cannot tell; whether llama-perplexity
parses the chat markers as control tokens; the repack GGUF path; Strata packs already BF16; the
`--pcie-frac` pin). None blocks merge; the first `ref --exec` / `build` on the card box answers most of them.