# FIX-REPORT - K2 accuracy-vs-llama.cpp tooling (review 2de704dcb, verdict FIX-FIRST)

Branch saguaro/q1-k2-accuracy-vs-llamacpp. Every finding in REVIEW-RESULT.md is fixed and committed
separately; nothing was skipped. All work was CPU-only inside the worktree - no GPU, no engine, no
llama-perplexity, no nvidia-smi, no path outside it. The plan's one test module
(`tools/accuracy/test_vs_llamacpp.py`) was run after each commit and is green at **29 tests** (the review
saw 26: +5 added, -2 removed with the dead parser, 1 replaced 1:1). Integration paths the module does not
wire (cmd_build, cmd_compare, the header sniff, the JSON writer) were checked with CPU-only scripts and
fixtures under `scratch/`. The card runs are listed at the end for the manager.

Commits, oldest first: `283cb22b1` → `d3ab4d845` → `c209fb59f` → `67fccda18` → `5381bb626` →
`cc81265da` → `71b406f96` → `58aaadcba` → `7914f6764` → `a79578542` → `12b7a2eee`.

## FIX-FIRST (blockers)

**1. `build` refuses its own source set, always.** FIXED - `283cb22b1`.
`cmd_build` built its code slice from `serve/server.py` lines 1-320, which carry the `IM_END` /
`IMAGE_PAD` / `VISION_START` marker constants at 283-285, so the `<|` guard rejected every build. The
slice now skips 283-285 (`rd(...,1,282) + rd(...,286,320)`); the fixed-corpus assembly moved out of
`cmd_build` into a testable `fixed_set_sources()` (the marker constants moved up beside it) and the
guard's data is wired to `test_fixed_sources_stay_marker_free`. This closes the review's note that
"no test wires cmd_build end to end, which is why this survived".

**2. Even trimmed, `build` still dies in `text_ids`.** FIXED - `d3ab4d845`.
`text_ids` encoded the chat with `specials=True` (the template's literal markers become the control ids
248045/248046) but then raised on ANY marker in head or tail - so the guard fired on every prompt,
because the rendered chat always sits in the head. `kl.cuts` tolerates extra `im_start` below root (its
`turn_at` is the LAST one), so the guard was stricter than the rule it protects. It now checks only the
scored TAIL (a marker there would move `turn_at` into the windowed part). `test_text_ids_guard_only_for_the_tail`
pins both directions; `test_cut_parts_and_scored_rows` shows an extra head `im_start` leaves the split at
2 parts.

**Bonus (found while wiring the build test, not in the review): `build`'s `short_read` was hardcoded
`tail + 8`, too small for the windowed part.** FIXED - `c209fb59f`.
The windowed part is the assistant header PLUS the text tail, so any tokenizer whose header is more than
a few tokens made the split check refuse every prompt - build still could not run with blockers 1-2
fixed. `short_read` is now derived from the largest actual windowed span (+8), exactly as `kl.py`'s build
does. `BuildWired.test_build_writes_a_set` wires `cmd_build` end to end with a fake tokenizer (TOK_DIR and
the `strata_tokenizer` import patched and restored) and asserts set.json, the rendered text and a
marker-free scored tail - the review's "no test wires build" gap, now closed.

## High

**3. `compare` materialises the whole reference in float64 + Python lists -> OOM on the 16K text.**
FIXED - `67fccda18`.
`read_ref_logits` returned `astype(np.float64)` of the entire `.bin` (~32 GB) plus a list-of-lists of
per-token logprobs for EVERY row (~100 GB of PyFloats at ~16.9K rows x ~248K vocab), and `cmd_compare`
argmaxed every row in pure Python. It now returns a lazy `RefRows` over a float32 memmap: a row's
log-softmax is computed on demand (only the ~1050 scored positions per prompt are touched), `.top1` is one
chunked numpy argmax pass, `rows_flat` is counted chunked; the sniff reads the 16-byte header with
`struct` instead of viewing the whole array. `cmd_compare` uses `rows_ref.top1`. Indexing and `len` are
unchanged, so `score_prompt` / `row_stats` / the tests stand. Verified: the smoke compare reproduces the
original numbers (4035x2048 u64, 3 flat, KLD 0.000000, same-top 100%, cov 0.988) and a consistent fixture
scores 200 positions at 100% same-top.

## Medium

**4. The header sniff cannot tell the two orders apart for real sizes.** FIXED - `5381bb626`.
The size test `a*v <= n_floats` is symmetric in rows/vocab, so once both dims clear the 1000 floor (any
real run) the first guess also matched a transposed header. `read_ref_logits` now takes `max_token_id` -
the largest token id the run produced - which lower-bounds the vocabulary (vocab > every id), so an
orientation whose vocab axis does not clear it cannot be the vocabulary. `cmd_ref` and `cmd_compare` pass
`set_max_token_id(setp)`. If several orientations still clear the floor, or none does, it refuses loudly
with the candidates named instead of guessing. `test_ambiguous_header_needs_vocab_floor` pins all four
cases; a consistent fixture (rows 1500 < max_id 1800 < vocab 2048, header in the ambiguous order) reads
back the right way round (u64 swap). NOTE: the old `scratch/smoke` fixture is now correctly REFUSED - its
reference vocab (2048) cannot represent the set's token 248046, i.e. it was internally inconsistent and
the old sniff only accepted it by luck.

**5. Four of the five suspects' switches are not in docs/SETTINGS.md, though the tool says they are.**
FIXED - `cc81265da`.
Verified by grep: `SAGUARO_SELECT_SIMT`, `SAGUARO_SELECT_OLD`, `SAGUARO_GDN_CHUNKED(_SM75)` and
`SAGUARO_KV_ROT` / `SAGUARO_KV_INT8_ROT` are absent from docs/SETTINGS.md (count 0); `--kv`,
`--pcie-frac`, `--pool-workers`, `SAGUARO_SELECT_SM75` and the glm/ds4 hooks are present. The switches
are real engine env vars, so the arms work - only the citations pointed at the wrong document. The module
docstring and the ARMS comment now say which switches are in SETTINGS.md and which are engine-source-only;
the `kv-fp16` / `select-simt` / `select-old` / `gdn-chunked` / `gdn-hilo` "why" strings cite their
switch's file:line (generate.cpp:3775/4330, qsa_select.cu:2075/2121, prefill.cpp:4062,
prefill/kernels.cu:879/2770, prefill/kernels.cu:2771); the REPORT table heading and the two affected rows
carry the same citations.

## Low / nits

**6. `ref-vs` accepts `--llama-arg` but never appends it.** FIXED - `71b406f96`.
`cmd_compare_shapes` now ends its llama-perplexity command with `+ a.llama_arg`, same as `ref_cmd_for`.

**7. `read_logpos` is dead inside the tool, a second parser that can drift from kl.py's.** FIXED -
`58aaadcba`. Removed the function, its two `LogposReading` tests and the docstring references; the row
format now has exactly one parser, `kl.py`'s `read_run`, which the tool uses. The now-unused `tempfile`
import went with them.

**8. `--ref-offset` sets `agree = nan`, which `--json` writes as bare `NaN` (invalid strict JSON).**
FIXED - `7914f6764`. The pinned shift is "not measured", so `align_agree` is now `None` (json `null`);
the `--json` write also passes `allow_nan=False` so a stray NaN/Inf can never be emitted as invalid JSON
again. Verified on the fixture: `--ref-offset` writes `align_agree: null`, the normal path a finite
value, both strict-parseable.

**9. `align`'s upper bound `max(sag_rows) - 1` excludes the feasible shift `s = max(pos)`.** FIXED -
`a79578542`. The bound is now `max(sag_rows)` (a shift `s` aligns sag pos with ref row `j = pos - s`, so
the largest feasible `s` is `max(pos)`, giving `j = 0`). Harmless with the +/-16 window on ~1K rows, but
an off-by-one. `test_max_pos_shift_is_feasible` pins it (a single sag row at pos 5 matching ref row 0 is
aligned only at s = 5, which the old bound could not see).

**10. A prompt absent from a run dir is skipped with no line.** FIXED - `12b7a2eee`. `cmd_compare` now
collects the set prompts missing from each run and prints `not in this run, skipped: <names>` before the
ALL line, so a `--only` run no longer "compares clean and shorter than it looks". Verified on a
two-prompt set whose run answered only one.

**11. `read_ref_logits` calls `b.view("<u8")` unguarded - an odd float32 count raises ValueError
(traceback) instead of a clean refusal.** FIXED - `67fccda18` (subsumed by the High-3 rewrite).
The whole-array `b.view` is gone; the sniff reads the 16-byte header with `struct` and a file that is not
a whole number of float32 words is refused with a clean `SystemExit`. `test_odd_size_clean_refusal` pins
both the odd-count and non-word-size cases.

## GPU / card-box runs left to the manager (NOT run here, by design)

No GPU code needs building (the diff is pure Python). The REPORT's card list stands, with the review's
addition that `build` runs first on the tokenizer box:

1. `build --out <dir>` on a box with the pack installed (CPU, but reads the tokenizer; `QFN_TOKENIZER` to
   move). Now wired end to end by `BuildWired`, so a tokenizer-box run is the real check, not a first.
2. `ref --set <dir> --out <refdir> --gguf <Q8_0 shard 1> --exec` - llama-perplexity on a card
   (`--llama-bin` defaults to /data/llm/llama.cpp-latest/build/bin, `-ngl 999`, `-c 20480`).
3. `ref-vs --gguf <Q4_K_M shard 1> --exec` - the llama.cpp-vs-llama.cpp row of the issue's table
   (now honours `--llama-arg`, nit 6).
4. `run --config <setup config>` (the base arm) and `attribution --config ... --dry-run` first, then
   without `--dry-run` - 10 engine loads; `compare` afterwards is CPU. `compare`'s memory is fixed
   (High 3), so the 16K reference no longer needs ~100 GB; the header sniff now disambiguates rows/vocab
   by the run's max token id (Medium 4), so a transposed read is refused rather than scored.
5. On the P40 box (sm_61): `select-sm75` and `gdn-hilo` are sm_75+ switches (no-ops there, the engine says
   so); `select-old`, `select-simt`, `kv-*`, `cpu-off` and the repack arms are the applicable ones.

## Open questions carried forward (unchanged from REPORT-k2-accuracy-vs-llamacpp.md)

The six open questions in that report still stand (llama.cpp arch support for qwen4exp; the base-file
header order - now handled by the vocab-floor sniff, which refuses loudly when it cannot tell; whether
llama-perplexity parses the chat markers as control tokens; the repack GGUF path; Strata packs already
BF16; the `--pcie-frac` pin). None blocks the card day.