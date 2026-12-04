# K2 - accuracy against llama.cpp, and where the difference comes from - REPORT

Branch saguaro/q1-k2-accuracy-vs-llamacpp, base dev. Tooling only, per the plan: nothing here touched a GPU
(no engine, no llama-perplexity, no nvidia-smi); the card runs are listed for the manager at the end.

## What changed

New tool `tools/accuracy/vs_llamacpp.py` - Saguaro's next-token distributions against llama.cpp's,
teacher-forced, reproducing GitHub #1's measurement (ref/issue1-quality.md: Saguaro Q8_0 KLD 0.018 / 94.6 %
same top token vs the llama.cpp Q8_0 reference) on our own fixed text set, plus an ATTRIBUTION mode: one
Saguaro run per suspect switch, each against the same reference. Subcommands:

- `build` (CPU): the fixed text set - repo-local chat (rendered with the template's literal
  `<|im_start|>`/`<|im_end|>` markers) + code + docs, ~2K and ~16K token prompts; token ids from the pack
  tokenizer (the same BPE the GGUF carries); the scored region is the last 1024 tokens of each prompt, read
  through the verify windows (`--short-read tail+8`, kl.py's split rule reused verbatim), the head batched.
  Needs the pack tokenizer, so it runs on a box that has the model installed.
- `ref` (prints by default; `--exec` on a card): the llama-perplexity base run
  (`--kl-divergence-base out.bin` dumps per-position next-token logits), PPL/KLD lines parsed into meta.json;
  `--kl-require` for builds that only dump with `--kl-divergence` set.
- `ref-vs`: llama-perplexity scoring one quant against those saved logits (`--kl-divergence
  --kl-divergence-base`) - the method behind the issue's llama.cpp-Q4_K_M row.
- `run`: one Saguaro arm over the set through tools/qfn/kl.py's runner (its FIXED determinism pins included;
  SAGUARO_LOGPOS + SAGUARO_LOGPOS_TOPK=64 + SAGUARO_DUMP_FIRST_LOGITS).
- `compare` (CPU): reference .bin vs run dirs. The two position axes are aligned by argmax agreement over a
  shift window, and the match is PROVEN: the reference's probability mass inside Saguaro's top-64 must reach
  a coverage floor (default 0.9) per row, 0.5 mean per prompt, or the verdict is NO and nothing is scored -
  a misalignment cannot quietly produce numbers. Metrics per prompt, per position bucket (512/2K/8K/16K/32K/
  128K) and ALL: mean/p99/max KLD (KL(ref || Saguaro) over the top-64 buckets + one rest bucket - the
  ds4_w4a8_kl.py coarsening: never negative, a lower bound), same-top %, confident top-1 (kl.py's 0.5-nat
  gap rule), both NLLs and PPLs from the same target token's full-vocabulary probabilities, and the top-K
  coverage itself.
- `attribution`: one run per suspect arm, then one compare over all arms; `--dry-run` prints every command
  (engine lines, env, repack steps) without starting anything.

## The suspects and the switches found in engines/qfn

`--kv` / `--pcie-frac` / `--pool-workers` / `SAGUARO_SELECT_SM75` and the glm/ds4 hooks are in
docs/SETTINGS.md's Qwen3.8-Flash-Next tables; `SAGUARO_SELECT_SIMT`, `SAGUARO_SELECT_OLD`,
`SAGUARO_GDN_CHUNKED(_SM75)` and `SAGUARO_KV_ROT` / `SAGUARO_KV_INT8_ROT` are real engine env vars that
are NOT in SETTINGS.md - they are cited by file:line in the table below and in each arm's `why`.

| suspect | arm(s) | switch |
|---|---|---|
| K/V int8 vs FP16 | `kv-fp16`, `kv-q4_0` | engine arg `--kv fp16\|int8\|q4_0\|k8v4` (setup writes int8; FP16 is the highest precision the engine has) |
| QSA selection forced dense | `qsa-dense` | **no engine switch** - said in the table instead of run: only the offline harness `engines/qfn/src/kernels/qsa_parity.cpp --qsa-dense` swaps the selection for every cell (it prints cell agreement, not a KL). Closest runtime switches, which change which cells are kept but never attend dense: `SAGUARO_SELECT_OLD/SM75/SIMT` |
| CPU-lane experts off vs on | `cpu-off` | `--pcie-frac 1` (every RAM-tier expert on the GPU over PCIe); base = kl.py's pinned `--pcie-frac 0` (CPU lane on). The pool has no off switch: `--pool-workers 0` means "all physical cores", said in the arm's why |
| hi/lo FP16 attention vs FP32 | `select-sm75` vs `select-simt` (+`select-old`) | the sparse-attention block scores: FP16 tensor cores with hi/lo splits (`SAGUARO_SELECT_SM75=1`, sm_75+; docs/SETTINGS.md) vs the FP32 tiled kernel (`SAGUARO_SELECT_SIMT=1` - the FP32 path exists; PR #2071 measured mean KL ~0.01 across it; qsa_select.cu:2075, not in SETTINGS.md) vs the warp kernel (`SAGUARO_SELECT_OLD=1`; prefill.cpp:4062, not in SETTINGS.md) |
| (same family) | `gdn-chunked`, `gdn-hilo` | the GatedDeltaNet recurrence: WY chunks (`SAGUARO_GDN_CHUNKED=1`; prefill/kernels.cu:879/2770, not in SETTINGS.md) and their FP16 hi/lo tensor-core form on sm_75 (`SAGUARO_GDN_CHUNKED_SM75=1`; prefill/kernels.cu:2771, not in SETTINGS.md) vs the serial recurrence |
| GGUF as-is vs --compat-bf16 repack | `compat-bf16`, `compat-asis` | a `tools/iq_pack.py --skip-experts [--compat-bf16]` step per arm and the engine run with `--pack` at the repacked folder; repack-vs-repack isolates the BF16 rounding of the small router/GDN/QSA/PLE projections (experts, attention projections, embeddings, PLE table unchanged) |

Arm args are appended after kl.py's FIXED block: the engine's parser re-reads every flag it meets
(generate.cpp's `else if (a == "--kv") o.kv = next(...)` loop), so the last copy wins - verified in the dry
run (`--kv int8 ... --kv fp16`, `--pcie-frac 0 ... --pcie-frac 1`). `--arch glm|ds4|mm3` are the plan's
hooks: glm carries `SAGUARO_GLM_KV_INT8` and `SAGUARO_GLM_CPU_LANE=0`, ds4 carries
`SAGUARO_DS4_MXFP4_WMMA_FP8` (whose own harness is tools/card_tests/ds4_w4a8_kl.py), mm3 has no documented
answer-changing precision switch - all unverified for those engines, extend on the card day.

## Files

- `tools/accuracy/vs_llamacpp.py` (new)
- `tools/accuracy/test_vs_llamacpp.py` (new)
- commits: `6b9ec1b15` the tool, `8c31943c9` the tests, `61c19519b` two honest-wording fixes found while
  smoke-testing, plus this report.

## Tests run (CPU only) and results

- `tools/accuracy/test_vs_llamacpp.py` - the plan's CPU test of the KL math on synthetic logits: **26 tests,
  OK**. Covers: identical truncated rows give KL 0; the rest-bucket term's exact value; the one-sided rest
  case (term dropped, clamped, and the 0.5 coverage that flags such a row as proving nothing); out-of-vocab
  ids fall into the rest bucket; never negative and a lower bound on the un-coarsened KL; same-top1 on the
  reference's full-vocab argmax; both NLLs from the same target token (Saguaro's from its logpos row's own
  column); the alignment finds a BOS-sized shift and refuses on nothing to match; the engine's real logpos
  row format parses (and a row without the top-K tail); a fabricated llama-perplexity base file round-trips
  through the header sniff in both orders and u32, trailing floats ignored, an unsniffable file refused; the
  ALL line and its per-position buckets; `override_args`; the 11 qfn arms cover the plan's five suspects
  with an honest no-switch note for QSA-dense; the coverage floor drops padded/shifted rows; `text_ids`'
  shape and its marker-cut guard on a fake tokenizer.
- Smoke runs (all CPU, output under scratch/smoke/): `attribution --dry-run` printed all 11 arms (10 engine
  commands + repack steps + the qsa-dense no-switch note); `run --dry-run --arm kv-fp16` showed the arm flag
  winning last; `ref` and `ref-vs` printed the llama-perplexity commands; an end-to-end `compare` over a
  synthetic ref.bin + logpos.tsv found the shift, scored 1031 positions with KLD 0.000000, same-top 100 %,
  coverage 0.988 and printed the bucket table; a deliberately weak-spike variant was REFUSED by the coverage
  guard (verdict NO) - the misalignment proof works in both directions.
- `build` was not run here: it needs the pack tokenizer (the model install), which is outside this worktree;
  its pure pieces (the engine split rule, the scored-row span, text_ids) are unit-tested.

## GPU / card-box runs for the manager (NOT run here, by design)

1. `build --out <dir>` on a box with the pack installed (CPU, but reads the tokenizer; `QFN_TOKENIZER` to move).
2. `ref --set <dir> --out <refdir> --gguf <Q8_0 shard 1> --exec` - llama-perplexity on a card
   (`--llama-bin` defaults to /data/llm/llama.cpp-latest/build/bin, `-ngl 999`, `-c 20480`).
3. `ref-vs --gguf <Q4_K_M shard 1> --exec` - the llama.cpp-vs-llama.cpp row of the issue's table.
4. `run --config <setup config>` (the base arm) and `attribution --config ... --dry-run` first, then without
   `--dry-run` - 10 engine loads; `compare` afterwards is CPU.
5. On the P40 box (sm_61): `select-sm75` and `gdn-hilo` are sm_75+ switches (no-ops there, the engine says
   so); `select-old`, `select-simt`, `kv-*`, `cpu-off` and the repack arms are the applicable ones.

## Open questions

1. Does the pinned llama.cpp at /data/llm/llama.cpp-latest build and run Qwen3.8-Flash-Next (arch qwen4exp)?
   The issue proves some llama.cpp does; if this checkout does not, pin a newer one (the plan allowed it) -
   the tool only needs `llama-perplexity` to accept the GGUF.
2. The base-file header: the sniffer accepts (rows, vocab) or (vocab, rows) as u64 or u32 and refuses loudly
   otherwise. If the pinned build writes another header, compare says so; extend the sniff.
3. Does llama-perplexity parse the chat markers in the text files as control tokens? If it BPE-splits them,
   the alignment coverage proof refuses and the fix is a marker-free text variant (or `--ref-offset`); the
   tool reports exactly this case rather than scoring it.
4. The repack arms guess the GGUF as `<config cwd>/model.gguf`; the config should carry `"native_gguf"`
   (shard 1) for those arms to be exact.
5. On Strata's own packs the small projections are BF16 already, so `compat-bf16` vs `compat-asis` may be
   bit-identical - the pair is designed to say that; the repack suspect matters for third-party quants
   (OrcaRouter IQ3_XXS-style) where those projections are quantized.
6. kl.py's FIXED pins `--pcie-frac 0` (the CPU lane computes every RAM-tier expert) for determinism; that is
   the "CPU lane ON" reading of suspect 3. To measure against the shipped default share instead, drop the
   pin through the config's `"user_args"`.
