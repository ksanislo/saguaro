# REVIEW-RESULT.md — n4 (63c8b66cc..HEAD): PolyStrata reference copy + roadmap

Verdict: **MERGE-WITH-NITS**

Diff: 84 files, all additions, zero modifications/deletions — 82 under `ref/polystrata/`
(451e5f39a), `ROADMAP-polystrata.md` (507555673), `REPORT-n4-polystrata-models.md` (27c212b95).
No source, build, or serve file touched: feature-OFF behaviour is byte-identical by construction;
the lock / thread / stdout-interleave checks are vacuous; `serve/qfn_engine.py` untouched, so no
`tools/saguaro/extract_qfn_engine.py` run is owed (REPORT:31-32 ✓). Commit hygiene ✓: three
commits, one per step, 82/1/1 files, no Co-Authored-By / Claude-Session / Assisted-by trailers.
The "-f past the shared ref/ exclude, the house way" claim checks out: the main repo's
`.git/info/exclude:39` carries `ref/` (same mechanism n3's 97b9526ae used). No secrets anywhere in
the added content; the absolute paths it contains (`/data/llm/ref/polystrata`, `/opt/rocm`,
`/data/gyro-s`, …) are upstream doc text and provenance notes, not commands run from here.

## MEDIUM

1. **Provenance of the 58K-line third-party copy is unverifiable from inside the worktree, and no
   upstream license text was committed.** `ref/polystrata/` has no `.git`; the seed appeared in the
   worktree mid-run untracked (REPORT:67-70, disclosed), and — unlike n3's `ref/gemma4`, which the
   n3 review (8ba8c7abd) verified byte-for-byte against `saguaro/hy4` blobs — nothing in our history
   pins these blobs, so "nothing kept was edited" (ref/polystrata/README.md:28-29) and the removal
   of the five self-extracted files before the commit (REPORT:19-20) cannot be re-checked here. No
   LICENSE/COPYING file is committed (`git ls-files ref/polystrata` — none) and the poly sources
   carry no copyright headers; MIT requires the license text to accompany the copy, so 57,995 lines
   of MIT code sit in the repo on the README's word alone (ref/polystrata/README.md:7). The worktree
   also still holds the whole uncommitted seed (bench-results, media, translations) as
   ignored-but-present files under `ref/`. Manager action: confirm the seed, and at the next Strata
   sweep pin a real upstream commit and re-diff — roadmap §6.6 (ROADMAP:286-288) and REPORT:75-77
   already ask for exactly this. Not a merge blocker; it is the one item to carry forward.

## LOW

2. **ROADMAP:18-19 "all still at the dev tip (n3 has only its step 0, 97b9526ae)" is false, and
   REPORT:37-38 repeats it ("n1's branch itself is still at the dev tip").** At the roadmap commit
   (12-03 01:44) every sibling branch was several commits past dev: n1 had 7c15ed97c, 38f0cbd7c,
   897d9aa78; n2 had 8e7adcda0, 302580447, 60d227327, 8172104d2; n3 had 97b9526ae, 5b53a05cf,
   1370e0973, 8ba8c7abd. The load-bearing claim next to it is true and verified — the q36 engine
   path is on dev (`engines/qfn/src/program/generate.cpp:2962-2978` family switch,
   `:2906-2913` `strata --families`, `engines/qfn/src/qwen35/q36_engine.cu` present) — and "what n1
   still owes is the catalog/setup side" matches n1's own ROADMAP-q36.md path B; only the
   branch-state sentence is wrong.

3. **ROADMAP:81-82 quotes groot.md as saying "tensor headers match that backend" — groot.md never
   says that.** The doc says `qwen35moe` is "already implemented by `strata-poly`"
   (ref/polystrata/docs/models/groot.md:3) and "Matching tensor headers alone are not a correctness
   or speed measurement" (groot.md:8-9, quoted correctly later at ROADMAP:282-283). A quoted
   sentence that is not in the cited file is the n3-review N1 class of error.

4. **ROADMAP:222 cites "GLM.md:76" for the REAP50 79 GB / ~60 GB row — glm.md is 68 lines; the row
   is glm.md:50.** (REAP50 59-66 tok/s at glm.md:19 ✓, patrickbdevaney link ✓.)

5. **ROADMAP:59-60 and :217 cite "CMakeLists.txt:917-920" / ":917-930" for `strata-dsv41` without
   the `engines/qfn/` prefix.** The quoted text ("a family switch in `strata` comes after first
   light", OFF by default) is verbatim at `engines/qfn/CMakeLists.txt:918-920`; the root
   `CMakeLists.txt:917-930` is unrelated ds4 CPU-bench rows. Same nit the n2 review filed as L1.

## NITs

6. **Numbers not evidenced by the committed snapshot** (plausible, but this roadmap's style is
   every fact cited): Laguna "XS.2 40L = 30B-A3B … M.1 70L = 230B-A10B" (ROADMAP:177-178) — the
   snapshot states only "S 2.1 is 118B-A8B" (laguna.hpp:1) and names M.1 without a size
   (laguna.cpp:76); LFM "40 layers = 24B-A2B, 24 = 8B-A1B" (ROADMAP:121) — not in lfm25.md or
   lfm2moe.cpp (the loader reads `n_layer_` from the file); Kolibri "`--kv q8_0` at 544 B a row"
   (ROADMAP:158) — Q8_KV.md:39-45 derives 544 for flint/lfm2moe shapes; kolibri1.cpp:83-85 computes
   row_bytes from the GGUF's own `n_kv * head_dim`, and no snapshot file states 544 for kolibri1.

7. **ref/polystrata/README.md:16 says the kept `engine/src/poly/` includes "their tests" — it does
   not.** No `*_test.*` file is in the commit (the commit message and REPORT:14-15 say tests were
   dropped; `git diff --name-only | grep -c test` = 0). The README contradicts the commit it
   describes.

8. **Paraphrases inside quotation marks / metric slips:** ROADMAP:279-280 "its own block guesses
   are off" — clover.md:30-32 says "PolyStrata leaves it off"; ROADMAP:85-86 "imatrix quant" —
   tiel.md:5 says "quantized for coding agents by peculiar-ragdoll" (no imatrix word);
   ROADMAP:234 "+15%/+37% answers" — DETAILS.md:1408 measures story +15% / code +37% *decode*, and
   notes 0.2.7 turned the prior on and 0.2.8 took it back (DETAILS.md:1645).

9. **ROADMAP:38 cites `engine.cpp:2494` for the architecture→class map** — the map lambda is
   engine.cpp:2485-2496 (2494 is the laguna line inside it); `clover_moe`→Qwen35 is engine.cpp:2442.

## What was re-verified green (file:line)

- q36 parity-debt claims (REPORT:44-46, ROADMAP:109-112, 267-269): READY prints only `stop`
  (q36_engine.cu:3667); `--max-context` default 32768 as `int` (:3724); fp16 KV only — the only
  `q8_0` hits in q36 are `native_q8_0_packed_*` weight packing (:1014-1020 etc.), KV conversion is
  `k_kv_f16` (:429, :1954); zero hits for yarn/elastic, session-dir, fatal-trace in the file;
  `SAGUARO_Q36_CPU_POOL` exists (:31, :1241).
- model_family.hpp:3-5 "close cousin", :60-62 CUDA/HIP-only refusal; saguaro.py:838 FAMILIES;
  engines/qfn/CMakeLists.txt:898-901 gfx906 gate; UPSTREAM.md:59 (§5) two-week sweep; 2c06c51a2's
  own message names PolyStrata's `STRATA_PEER_DIRECT_SIGNAL`; a1 c2545e56b "13 columns", a2
  ea56ad97d; `tools/saguaro/rename_upstream.py` and `tools/qfn_fit.py` exist; PR #1208 LATER for
  Q8_32 KV (docs/triage/TRIAGE-upstream-prs-20261124.md:148); 20.6 tok/s 1x T4
  (docs/BENCHMARKS.md:28).
- Line counts exact: engine.cpp 11,121; lfm2moe 489, flint 509, kolibri1 562, deepseek4 605,
  glm5next 613, laguna 618, gemma4 963, qwen35 1,589, inkling2 3,755 + inkling2.cu 6,355;
  ik2_main.cu 16,635; ds4_model.cu 26,383.
- Snapshot cites: engine.cpp:15 (laguna no Metal kernels), :2442 (clover_moe); Q8_KV.md:9 (laguna
  S 2.1, allowlist); flint.md:5 (15,232 vs 28,672 B, 1.4 GB, 14 of 49 layers); lfm25.md:5,56-57
  (2 GB, LFM Open License $10 M); clover.md:48 / flint.md:56 / kolibri.md:53 Apache 2.0;
  groot.md:8-9; AMD_HIP.md:584-588 (Windows 9070 XT, Tiel UD-Q3_K_XL, 8,031/10,496 experts, 2,750
  read, 55-75 write); BACKENDS.md:140 (V100 1,017/91, 2,179/93), :18-19 (Ornith 14.4-23.7 /
  44.5-132.6 GB); DETAILS.md:2035-2039 (GDN MMA cc 8.6/8.9/12.0/12.1, SM80/90/100 not enabled,
  Volta m8n8k4 under `-DSTRATA_EXPERIMENTAL_SM60=ON`; sm_75 kernels off until asked,
  DETAILS.md:1462-1465), :2061-2062 (RX 5700 XT, 43% useful columns), :1408 (ROUTE_PRIOR 12 GB);
  glm5next.cpp:20 kAttnRows=32; inkling.md:17-18 (219.6/255.2 write, 4,202 read), :333-338
  (DFlash2 SafeTensors I8/NVFP4/BF16); deepseek.md:17 (56/1,040); glm.md:17,19 (59-66);
  lfm25.md:39-40 (b11540 53/530 vs 3,540/71-73 ≈ 7x); tiel.md (74-97 / 316-352 write,
  1.6-1.7K / 7.5-8.1K read); kolibri1.cpp:60 sigmoid_logit_add; kolibri.md:5-6 (19,200 experts,
  four-in-five 513); laguna.cpp:4 (Flint's structure but for the sinks), :462-468 (softplus gate,
  YaRN turn); q36_engine.cu:12 (256 / top-8).

## Tests / GPU

The plan names no test module (PLANNING only: "read code, write the roadmap; no engine code, no
GPUs, no model downloads"), and the diff is markdown + reference copies — nothing runnable; the
REPORT's "none run, none owed" (REPORT:52-56) matches the a2/n3 precedent. No GPU touched; the
REPORT's empty manager GPU list (REPORT:58-63) is consistent with a diff that builds nothing.
Nothing was run here beyond git/read-only greps; no GPU, no engine, no path outside the worktree.
