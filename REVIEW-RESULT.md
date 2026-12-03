# REVIEW-RESULT - N1 q36 roadmap (re-review of 63c8b66..HEAD: 12 commits, 7c15ed97c .. eb8e8e990)

MERGE

Docs + vendored specs only (10 files, +4,348, no code). The FIX-FIRST review (81175f93d)
and the fix pass (9ef1a0549 .. 754aaad3e, FIX-REPORT.md) are both re-verified here: every
fixable finding is fixed and every corrected claim re-measured in this worktree and found
true. Nothing above Info remains; the decision (path B) stands on the evidence, which
again holds line by line. Findings first, then the fix ledger and the brief checklist.

## Findings (all Info; no action required to merge)

1. **One-line cite drift in the new Ornith facts.** ROADMAP-q36.md:113-116 and
   ref/q36-notes.md:192-195 cite `ref/polystrata/docs/ORNITH.md:4,11-13` for the 122B
   sibling's "(48 trunk layers[, ~14B active])"; those two numbers are at ORNITH.md:14
   (repeated :40). The cited range does hold everything else claimed (:4 = 122B on
   `qwen35moe`; :11-13 = 35B APEX quants 14.4-23.7 GB), and BACKENDS.md:18-19 covers the
   file lists - same ±1 class as the fixed finding 6.
2. **List-cite placement.** ref/q36-notes.md:157-159 names `laguna` in the strata-poly
   model list whose cite is `docs/BACKENDS.md:16-28` - that table (verified line by
   line: GLM5.3/Qwen3.6/Ornith x2/Gemma4/Tiel/MiniCPM-V/DeepSeek/LFM2.5/Flint/Kolibri/
   Clover/Inkling) does not include laguna, and laguna appears nowhere in BACKENDS.md.
   The note hedges correctly with its own file cite (`engine/src/poly/laguna.cpp`, which
   exists), and the plan's ALSO line lists laguna too - so the fact stands, the anchor
   is loose.
3. **Grep-scope wording.** FIX-REPORT.md:46 says "`grep -rn rope_table_rows` = 0 hits
   confirmed" at 88183571e; the deliverables (ROADMAP + notes) were and are clean, but
   REVIEW-RESULT.md:44 (committed earlier, quoting the old bug) meant the tree-wide grep
   was not 0 then and is 3 today (all three are the review/fix docs themselves).
4. **Stale descriptor.** REPORT-n1-qwen36-35b.md:6 "What changed (2 commits)" - the
   branch now carries 12 (report content was updated twice since; FIX-REPORT.md:1
   documents the fix commits). Cosmetic.
5. **Carried over, deliberately open (prior finding 8).** Byte-identity of the four
   vendored specs vs pinned SHA `272aad8b984a...` cannot be checked here (the fetch the
   README's own recipe needs is outside this run). Internal checks all pass: README
   table rows added (+3), `qwen4exp.cpp:9-10` carries the `[TAG_QWEN4_REIMPLEMENT]`
   header quoted, qwen35moe.cpp is 741 lines so every cited range (:133-138 nextn
   tensors, :287-356 gated-attention graph, :322-333 `ggml_rope_multi`, graph_mtp
   :551-741) lands, `llama-arch.cpp:41-43` = qwen35/qwen35moe/qwen4exp as cited.
   Manager with network: `cmp` against the README's re-fetch recipe.

## Fix ledger - all seven fixable findings verified fixed

1. **static_assert count** (9ef1a0549; ROADMAP:35-43, notes:66-79, REPORT:31-33):
   re-measured exactly as written - `src/kernels/cuda/` holds 54 files, 12 reference
   `kCompiledGeometry` in 13 lines (`qsa_pattn.cu` twice; the 13 lines belong to 12
   `static_assert`s, one spanning :58-59); 23 Metal files with 0 references to the name
   or the header and exactly one `static_assert` in the whole tree (`moe_mm.metal:135`,
   format units); no HIP kernel tree (`CMakeLists.txt:74-79`: gfx906 compiles "the same
   .cu sources ... as HIP"); tree-wide the name occurs 21 times = `geometry.hpp:6,71`
   (comment + definition) + 19, whose breakdown (13 + `cpu/expert.hpp:39` +
   `native_dense.cpp:159` + `gguf_reader.hpp:659,793` + 2 in `gguf_geometry_test.cpp`)
   matches notes:70-73 line for line.
2. **ALSO / PolyStrata** (6b8a16bf5; ROADMAP:74-116 + OQ5 :254-258, notes:151-200,
   REPORT:48-53): read from the in-tree untracked copy `ref/polystrata/` only
   (`/data/llm/ref/polystrata` stayed unread; `git check-ignore` confirms ref/ ignored
   by the shared exclude). Every cite re-read: `engine/src/poly/` = 113 files / 63,931
   lines, `qwen35.cpp` 1,589 (:11 `native_mmvq.hpp`, :66 `check_draft_block`, :785 +
   :805-817 M-RoPE axes); `BACKENDS.md:228,266` (Engine-derived arches), :16-28 model
   table, :17-19 (Qwen3.6 quants; Ornith APEX 14.4-23.7 GB; 122B sibling), :2322-2324
   (`--family qwen36-strata`, Q3_K refusal), reads table at :2339 (8,958 vs 5,666);
   `conversations.hpp:1-14,40,258,293` (park/checkpoints/save/restore); `main.cpp:85,
   363,446-457,1341` (`READY %d stop`, BYIELD, stdin STOP); `deepseek4.cpp:120-127`
   (the yarn reader is deepseek4's; `qwen35.cpp` grep-yarn = 0); `OLDER_GPUS.md:24-27,
   43,259,338`; `MULTI_GPU.md:361-366` (strata-poly layer split). Verdict per phase is
   supported and moves A-vs-B not at all, as stated.
3. **rope_table_rows -> rope_scaling.hpp** (88183571e; ROADMAP:165-167, notes:184):
   `engines/qfn/include/strata/kernels/rope_scaling.hpp` exists and
   `metal/src/engine/setup_host.cpp:17` includes it; 0 hits in the deliverables.
4. **1.1 GiB attribution** (85f9b032c; notes:217-221): `git show c2947a923` re-read -
   the hybrid-start VRAM *refusal* fix computes "N MiB needed, M MiB free" at run time;
   message and diff carry no fixed figure (grep 1.1/GiB = 0). Now stated as an estimate.
5. **"bolded geometry fields"** (946a26f85; ROADMAP:32-35, REPORT:29-34): the check is
   family + 19 fields (`family_layout.hpp:104-142`), the run-time-sizes comment is :103,
   no PLE field in the table :113-133, and `q36_engine.cu:972-973` really does accept
   256 experts / top-8 ("< = 512 experts, top-k <= 15" refusal string at :973).
6. **Cite drift** (30f080dd2): `llama-arch.cpp:42-43` (qwen35moe :42, qwen4exp :43) ✓;
   family switch spans :2962-2978 with `#if SAGUARO_HAVE_QWEN35` at :2962 and `#endif`
   at :2978 exactly ✓; sampling dict at `engines/qfn/serve/server.py:9253-9254` (:9252
   comment; `FAMILY_MODEL_NAMES` :9241; tokenizer default :9557) ✓.
7. **unittest cwd** (754aaad3e; REPORT:86-88): module at
   `engines/qfn/serve/test_q36_config.py` (exists; asserts vision->`--vision`,
   parallel->`--batch N`), dotted name needs cwd `engines/qfn` - correct.

## Brief checklist - all pass

- Feature OFF / byte-identical paths: the diff adds no executable file - engine,
  driver, setup, tools and `serve/qfn_engine.py` untouched over the whole range
  (name-only diff = 10 doc/spec files; qfn_engine.py's last change 2b1a62977 is outside
  the range). No `server.py` edit, so nothing to re-extract; the generator rule is
  recorded for future phases at ROADMAP:127-129. Locks, threads, stdout interleaving:
  N/A (docs-only).
- Tests exercising the change: the plan names no test modules (planning task), none run
  by coder, fix pass or prior review - correctly reported three times. Re-ran the
  coder's CPU build check `g++ -std=c++17 -fsyntax-only -I engines/qfn/include
  engines/qfn/tests/core/model_family_test.cpp` -> rc=0 (scratch/review/syntax.log).
- Evidence re-verified independently this pass (beyond the ledger): geometry fixtures
  `model_family_test.cpp:53-54` (41/2048/16/2/256/256/8/512/512 vs 48/2560/24/2; vocab
  248320 at :223-224,:239), `family_layout.hpp:63-66` zeroes hc/idx for qwen35moe,
  `geometry.hpp:5-9,24-25,46,71`, `generate.cpp` = 26,913 lines with `--families` :2909
  and SAVE/RESTORE :20576, elastic :227-271,:619, `READY %lld stop` :13765 gated by the
  server's `can_pause` (`serve/server.py:1724`), VLEND/VRECLAIM Flash-Next-only (:13309
  vs 0 hits in src/qwen35), q36 = 5,314 lines (engine 3,966, q36ref 832) with header
  :1-3, caps :972, greedy MTP :1193, READY :3667, `--mtp` present, 0 SAVE/yarn/
  cudaSetDevice; history: import 4f780fe71 ("from commit '81cdd6a1...'") carries
  src/qwen35, CMake :892-913 (gfx906 refusal as quoted), `7bc1bbb3e` on branch
  `saguaro/hy4` = upstream 6e38f588a, CMake VERSION 0.1.64, engine 4,188 (+222), five
  headers + tests, widening quoted verbatim at :962-968; the nine named commits all
  exist, are ancestors, and their messages match what is quoted (incl. c2947a923);
  `tools/qwen35/` absent in the tree, present at 6612542e1 (q36_lgcmp.py,
  q36_vision_cmp.py, q36_llama_dump.cpp at the three named commits); Saguaro-side
  silence re-run (`saguaro.py`, `setup.py`, `serve/`, `tools/card_tests`: 0 matches);
  memory math recomputes (22,528 B/cell = 11 kv layers x 2 x 256 x 2 f16 = 22.5 KB,
  0.74 GB @ 32K; GDN 30 x 32 x 128 x 128 f32 = 63 MB (+4 conv = ROADMAP's 67); 35.47B
  params, 33.17B MoE = 93.5%; bpw rows agree within their rounding); MODELS.md:41 tells
  the quoted "one 16 GB card with ~96 GB of RAM" row; `pause.py:19`, `qfn_fit`,
  `tools/maya_quants.py`, `tools/qfn/download.json`, `tools/qfn/speed.py`,
  `vision-qfn` (tools/vision/CMakeLists.txt:105), all named card tests, and
  `docs/UPSTREAM.md` §4 + the intake section (CONTRIBUTING.md:27-31) exist.
- No secrets: regex scan of all 10 added/changed files clean. No code with out-of-repo
  paths; `/data/llm/...` strings occur only as the plan's own read-only reference list,
  each marked unread by the runs that wrote these docs.
- Commit hygiene: 12 commits, one topic per step, each staging only its own files
  (ref/ ones force-added past the shared `ref/` exclude - check-ignore resolves it;
  `ref/polystrata` correctly remains untracked); zero Co-Authored-By / Claude-Session /
  Assisted-by lines; working tree clean.

## Tests

- Run here: the coder's CPU syntax check of `model_family_test.cpp` only (clean); no
  test module of any kind executed - the plan names none. No GPU, no engine, no
  nvidia-smi, nothing outside the worktree read or written.
- Left to the manager (as in REPORT-n1-qwen36-35b.md:72-88 and FIX-REPORT.md:90-97,
  confirmed against engines/qfn/CMakeLists.txt:892-913): `engines/qfn` CUDA/HIP builds
  incl. `strata-q36`/`strata-q36ref` (every build but gfx906; tiers CMAKE_CUDA_-
  ARCHITECTURES=61/75, HIP gfx1100/gfx1201), `saguaro-qfn --families` + family switch
  on a qwen35moe GGUF, `q36ref` + `tools/qwen35/q36_lgcmp.py` restored from 6612542e1/
  8bfef49c5/78c5cbbc2 (KL/top-1 vs llama.cpp), `q36_vision_cmp`, then post-P1 card
  smoke (`end_marker.py`, `health.sh`, `cardrun.py`) and per-phase `pause.py`,
  `save_restore.py`, `park.sh`, `elastic_start.py`, `p40_sweep.sh`. CPU-optional: the
  `model_family_test` binary, `python -m unittest serve.test_q36_config` (cwd
  engines/qfn), `qwen35_sampling_test`. Network-optional: finding-5 `cmp` of the four
  vendored specs.
