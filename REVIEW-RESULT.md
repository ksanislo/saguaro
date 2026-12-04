# REVIEW-RESULT - K2 accuracy-vs-llama.cpp tooling (5b832cb..d4c7181)

FIX-FIRST

Reviewed `git diff 5b832cbf..HEAD` (3 new files: `tools/accuracy/vs_llamacpp.py`,
`tools/accuracy/test_vs_llamacpp.py`, `REPORT-k2-accuracy-vs-llamacpp.md`; nothing existing touched)
against PLAN-k2-accuracy-vs-llamacpp.md and REPORT-k2-accuracy-vs-llamacpp.md. Commands run here (CPU only):
`tools/accuracy/test_vs_llamacpp.py` -> 26/26 OK, and two read-only repro scripts under `scratch/` (below).
No GPU touched; no code edited. The two build blockers are statically reproducible; the card day hits them first.

## Blockers (build cannot run; both must go before merge)

1. **`build` refuses its own source set, always.** `cmd_build` builds `code` from
   `rd("serve/server.py", 1, 320)` (vs_llamacpp.py:346) and then rejects any source containing `<|`
   (vs_llamacpp.py:348-352). `serve/server.py:283-285` are `IM_END = "<|im_end|>"` etc., inside lines 1-320.
   So every `build` invocation prints "the code carry a special-token marker" and returns 1. The REPORT itself
   says build was never run (REPORT:80-81) - no test wires `cmd_build` end to end, which is why this survived.
   (The other four slices are clean: I checked `"<|"` at verify.cpp 1-420, prefill.cpp 4040-4135,
   qsa_select.cu 1700-1800, SETTINGS.md 2187-2400 -> none.)
2. **Even trimmed, `build` still dies in `text_ids`.** `chat` is rendered with literal `<|im_start|>` /
   `<|im_end|>` (vs_llamacpp.py:342) and `text_ids` encodes with `specials=True` (vs_llamacpp.py:279); the pack
   tokenizer matches CONTROL tokens exactly then (engines/qfn/tools/strata_tokenizer.py:135-148), so the guard at
   vs_llamacpp.py:285-286 fires on every prompt. Reproduced with the test module's own FakeTok
   (scratch run: `text_ids SystemExit: the head cut landed on a chat marker`), and the existing
   test_vs_llamacpp.py:315-319 proves the guard. `cmd_build` and `text_ids`'s documented contract contradict
   each other: one embeds markers by design, the other raises on any marker in head or tail (and markers in
   head at index 0 are unavoidable when the chat is first in `text`). Note the split rule `kl.cuts` (kl.py:120-134)
   actually tolerates extra IM_START ids below `root` - the guard as written is stricter than the rule it protects.

## High

3. **`compare` materializes the whole reference in float64 + Python lists -> OOM on the 16K text.**
   `read_ref_logits` loads the `.bin` and returns `astype(np.float64)` (vs_llamacpp.py:437) then a Python
   list-of-lists of per-token logprobs for EVERY row (vs_llamacpp.py:442); `cmd_compare` additionally argmaxes
   every row in pure Python (vs_llamacpp.py:705). With a ~248K-vocab pack (marker ids 248045/248046) and ~16.9K
   rows, that is a ~16 GB .bin -> ~32 GB float64 + ~100 GB of PyFloats, even though the scored tail + the ±16
   alignment window need only ~1050 rows per prompt (the file itself is llama.cpp's output; the extra copies are
   the tool's). Keep rows float32 numpy and slice the needed window before log/argmax.

## Medium

4. **The header sniff cannot tell the two orders apart for real sizes.** The candidate test at
   vs_llamacpp.py:424-427 uses `a*v <= b.size` - symmetric in `a`/`v` - so once both dimensions sit in
   `1000 < v < 10M` (any real run: rows 2048/16384, vocab ~248K) the FIRST guess `(rows, vocab)` also matches a
   file whose header is actually `(vocab, rows)`, and the file is silently reshaped transposed. Reproduced
   (scratch run: a (vocab=2048, rows=1500) u64 header reads back `n_rows=2048, n_vocab=1500, shape=u64`). The
   round-trip test (test_vs_llamacpp.py:182-199) only passes because its nrows=3 is below the 1000 floor. The
   coverage proof will usually refuse the garbage, but "refuses with a misleading message" beats the promised
   "refuses loudly" (REPORT:99-100) only by luck. Disambiguate (e.g. against the vocab the run's logpos ids need,
   or flat-row position) or refuse when both orders fit.
5. **Four of the five suspects' switches are not in docs/SETTINGS.md, though the tool says they are.**
   vs_llamacpp.py:36-38/83 and the REPORT table attribute every switch to docs/SETTINGS.md. Verified present
   there: `SAGUARO_SELECT_SM75` (SETTINGS.md:2305), `--kv fp16|int8|q4_0|k8v4` (:2345), `--pcie-frac` (:2362),
   `--pool-workers` (:2363), `SAGUARO_GLM_KV_INT8` (:184), `SAGUARO_GLM_CPU_LANE` (:72, `0` = off),
   `SAGUARO_DS4_MXFP4_WMMA_FP8` (:2111). Absent from SETTINGS.md (even without the `SAGUARO_` prefix):
   `SAGUARO_SELECT_SIMT`, `SAGUARO_SELECT_OLD`, `SAGUARO_GDN_CHUNKED`, `SAGUARO_GDN_CHUNKED_SM75`,
   `SAGUARO_KV_ROT`/`SAGUARO_KV_INT8_ROT`. They are REAL engine env vars - verified in sources:
   qsa_select.cu:2075/2121 (FP32 tiled SIMT scorer), prefill.cpp:4061-4063 (SELECT_OLD warp kernel),
   kernels.cu:2768-2792 (GDN chunked + sm_75 hi/lo), generate.cpp:3775/4330 (KV rotations) - so the arms work;
   the doc citation and the REPORT table entry just point at the wrong document. Cite the sources, or fix the
   wording ("found in engines/qfn", not "(docs/SETTINGS.md)").

## Low / nits

6. `ref-vs` accepts `--llama-arg` (vs_llamacpp.py:807 via `common_llama`) but `cmd_compare_shapes` never appends
   it (vs_llamacpp.py:527-531) - silently ignored.
7. `read_logpos` (vs_llamacpp.py:393-404) is dead inside the tool: `cmd_compare` uses `QK.read_run`
   (vs_llamacpp.py:695) and only the unit tests call it - a second parser for the same verify.cpp format that can
   drift from kl.py's.
8. `--ref-offset` sets `agree = nan` (vs_llamacpp.py:707-708), which `--json` writes as bare `NaN`
   (vs_llamacpp.py:737-738) - invalid strict JSON downstream.
9. `align`'s upper bound is `max(sag_rows) - 1` (vs_llamacpp.py:219); the shift `s = max(pos)` (one row in range,
   j=0) is feasible and excluded. Harmless with the ±16 window on 1K rows; off-by-one nonetheless.
10. A prompt absent from a run dir is skipped with no line (vs_llamacpp.py:701-702) - a `--only` run compares
    clean and shorter than it looks; say so.
11. `read_ref_logits` calls `b.view("<u8")` unguarded (vs_llamacpp.py:417) - an odd float32 count raises
    ValueError (traceback) instead of the clean SystemExit refusal.

## Checked and fine

- **Feature OFF byte-identical**: the diff adds three files only; no existing module, engine or serve file is
  touched (verified with `git diff --stat`), so existing behaviour is unchanged by construction.
- **Generated file rule**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` do not appear in the diff -
  not implicated; nothing to regenerate.
- **Locks/threads/stdout**: no new locks or threads; the engine-reader thread is kl.py's existing one
  (kl.py:213); `cmd_ref`/`ref-vs --exec` capture subprocess output (`capture_output=True`,
  vs_llamacpp.py:495,534), dry runs only print - no interleaving added.
- **KL math**: `kl_ref_topk` (vs_llamacpp.py:153-179) matches ds4_w4a8_kl.py:76 `kl_rows`' coarsening rules
  (-100 clamp, one-sided rest dropped, lower bound, never negative); 26/26 CPU tests OK, and they exercise the
  real change (math, alignment, both readers, arms, coverage floor, `override_args`).
- **Arm wiring**: arm args land after kl.py's FIXED block (kl.py:178,202 + vs_llamacpp.py:586-590,618-621);
  last-copy-wins verified in generate.cpp's else-if arg loop (`--pack` :2994, `--kv` :3049, `--pcie-frac` :3194).
  qsa-dense no-switch claim verified (qsa_parity.cpp:375-379 "attend to EVERY cell"). iq_pack repack command
  uses real flags (`--gguf`, `--out`, `--skip-experts`, `--compat-bf16` - iq_pack.py:343-344). GLM/ds4/mm3 hooks
  match SETTINGS.md rows. GitHub #1 numbers match ref/issue1-quality.md:3-9 exactly; PR #2071 ~0.01 matches
  kl.py:24-26.
- **Paths/secrets**: no secrets; repo-external paths are the two the plan allows and no CPU mode reads: the
  `LLAMA_BIN` default (vs_llamacpp.py:76, the plan names /data/llm/llama.cpp-latest) and kl.py's `TOK_DIR`
  (kl.py:17, used by build only, `QFN_TOKENIZER` to move); all build source reads are repo-local (vs_llamacpp.py:
  323-347).
- Dry-run honesty: every GPU mode is print-only without `--exec`/`--dry-run`; nothing in the diff executes a GPU.

## GPU / card-box runs left to the manager (not run, not runnable here)

The REPORT list stands unchanged; add: after fixing blockers 1-2, run `build` first on the tokenizer box, then
`ref --exec` / `ref-vs --exec` (llama-perplexity on-card), `run` / `attribution` without `--dry-run` (10 engine
loads; `compare` afterwards is CPU but see finding 3's memory). No GPU code needs building (pure-Python diff).
