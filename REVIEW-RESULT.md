# REVIEW-RESULT - N1 q36 roadmap (review of 63c8b66..HEAD: 7c15ed97c, 38f0cbd7c, 897d9aa78)

FIX-FIRST

The diff is docs + vendored specs only (8 files, +3,978, no code). The decision (path B)
is independently sound, but the deliverables contain one false quantitative claim in the
decision's key reasoning, and the plan's explicit third-candidate requirement (PolyStrata)
is silently unaddressed. Both are cheap fixes in the same three files.

## Findings

### Medium

1. **The static_assert count is wrong - the decision's lead evidence.**
   ROADMAP-q36.md:28-31 ("Kernels `static_assert` their constants against
   `kCompiledGeometry` ... across 54 CUDA files, 23 Metal kernels and the HIP set"),
   REPORT-n1-qwen36-35b.md:29-31 (same claim) and ref/q36-notes.md:66-70. Measured:
   `engines/qfn/src/kernels/cuda/` holds 54 files but only 12 reference
   `kCompiledGeometry` and 17 contain any `static_assert`;
   `engines/qfn/metal/kernels/` holds 23 files with **zero** `kCompiledGeometry`
   references (`geometry.hpp` is not included from Metal at all) and exactly one
   `static_assert` (moe_mm.metal:135, format units, unrelated); there is no separate
   HIP kernel tree (0 references in `engines/qfn/tests/hip`). 54 and 23 are directory
   file counts, not assert counts, and the Metal half is simply false. (The notes'
   "19 references" itself is accurate: 21 occurrences minus the comment + definition in
   geometry.hpp:6,71.) The path-A blocker stands without it -
   `compiled_geometry_mismatch` (family_layout.hpp:104-142) does refuse the differing
   fields one by one, verified - but the docs must say what is true: the fields are
   refused at load via `family_layout.hpp`, and 12 CUDA kernel files (plus
   `native_dense.cpp` and the CPU expert header) pin via static_assert.
2. **The plan's "ALSO" requirement is unmet: PolyStrata is never considered.**
   PLAN-n1-qwen36-35b.md:25-29 (Ken 12-02): treat PolyStrata's `engine/src/poly`
   (CUDA sm_60/70/75 + HIP, runs qwen35moe via its `qwen35.cpp`) as a third candidate
   to port from and "compare its feature set to ours; prefer porting proven code".
   Zero mentions of PolyStrata/simplexai/poly in ROADMAP-q36.md, ref/q36-notes.md or
   the report, and the open questions (ROADMAP-q36.md:187-197) do not acknowledge the
   gap. This was doable fully in-tree: `ref/polystrata/engine/src/poly/qwen35.cpp`
   exists in the worktree (untracked, ignore-only), even though `/data/llm/ref/*` was
   correctly refused. P2-P6's per-feature port plan should at least be checked against
   it (or the omission written down as a deliberate, reasoned open question).

### Minor

3. **Dangling file reference.** ROADMAP-q36.md:110-111 cites "`rope_table_rows.hpp`" -
   no such file exists anywhere in the repo. The shared contract is
   `engines/qfn/include/strata/kernels/rope_scaling.hpp` (used by the Metal engine,
   e.g. engines/qfn/metal/src/engine/setup_host.cpp).
4. **Unsourced attribution.** ref/q36-notes.md:159 attributes "engine buffers ~1.1 GiB
   at 8K" to "upstream commit c2947a923's own number"; that commit (a VRAM-refusal fix)
   contains no such figure in message or diff. Present it as an estimate (as
   ROADMAP-q36.md:151 does) or re-source it.
5. **"Every differing field ... refuses" overclaims.** REPORT:29-31 /
   ROADMAP:28-36 with the ROADMAP:16-24 table: `compiled_geometry_mismatch` explicitly
   excludes expert count and top-k ("run-time sizes", family_layout.hpp:103,105 - and
   q36's own caps accept 512/15, q36_engine.cu:972), and has no PLE field
   (family_layout.hpp:113-133). The bolded geometry fields in the table are refused;
   "every differing field" is not.
6. **Line-citation drift (content all verified):** ref/q36-notes.md:14 cites
   llama-arch.cpp:41-42 for both arches - qwen35moe is at :42, qwen4exp at :43 (:41 is
   `qwen35`); ref/q36-notes.md:99 cites server.py:9252-9253 for the qwen35moe sampling
   dict - it is at server.py:9253-9254; the family switch cited as generate.cpp:2963-2975
   spans :2962-2978 (`#if`/`#endif`).

### Info

7. REPORT:76 suggests `python -m unittest serve.test_q36_config` - the module lives at
   `engines/qfn/serve/test_q36_config.py`; the command only resolves with
   cwd=`engines/qfn`.
8. **Could not verify:** byte-identity of the four vendored specs against pinned SHA
   `272aad8b9...` (network fetch is refused for this reviewer). Internal checks pass:
   llama.cpp-style sources, README table matches, `qwen4exp.cpp:9-10` tag,
   `qwen35moe.cpp` line cites (133-138, 322-333, 551-741) are consistent. A manager
   with network may `cmp` against the README's own re-fetch recipe.

## Brief checklist - what passed

- Feature OFF / behaviour: diff adds no code; `serve/qfn_engine.py` and all engine,
  setup and tools sources untouched (diff name-only: only ROADMAP/REPORT/ref/). Locks,
  threads, stdout interleaving: N/A (docs-only).
- Generated file: `serve/qfn_engine.py` unchanged; no `server.py` edit; nothing to
  re-extract. ✓
- No secrets (regex scan of all 8 added/changed files, clean). No added code uses paths
  outside the repo; the `/data/llm/...` strings in the docs are the plan's own
  read-only-reference list, each marked unread.
- Tests exercising the change: the plan names no test modules (planning task); none run
  by the coder, correctly reported. Re-ran the coder's CPU build check
  `g++ -std=c++17 -fsyntax-only -I engines/qfn/include engines/qfn/tests/core/model_family_test.cpp`
  - clean, as claimed.
- Commit hygiene: 3 commits, one per step, each staging only its own files; no
  Co-Authored-By / session / Assisted-by lines; working tree clean.
- ref/ force-add (REPORT open Q3) is accurate: the shared
  `/data/llm/maya/.git/info/exclude:39` ignores `ref/` (verified with an untracked path).

## Spot-verified claims (all true, file:line checked)

- Geometry table vs `tests/core/model_family_test.cpp:53-54` fixtures and
  `family_layout.hpp:63-66,72-76,104-142,159-242,184-188,231-237`; compiled defaults
  2560/48 in `geometry.hpp:24-25`; refusal quote `geometry.hpp:5-9`;
  `llama-arch.cpp:42-43`; both families in `model_family.hpp:21-25` ("same tokenizer"
  :3-5); guard `gguf_reader.hpp:626-644,834-840`.
- static_assert examples `fused_gr.cu:39`, `native_qsa_indexer.cu:37`,
  `qsa_decode_attn.cu:25`; `generate.cpp` 26,913 lines, `--families` :2909, family
  switch :2962-2978, SAVE/RESTORE :20576, elastic :227-271/:619; `READY %lld stop`
  :13765 (pause is gated on the READY word by the server: serve/server.py:1724, and
  other engines say it, serve/server.py:1805 - the q36 gap claim holds).
- q36: 5,314 lines total, engine 3,966, `q36ref.cu` 832; header quote :1-3; caps :972;
  greedy-MTP :1193; READY :3667; sincos rope :253-286 with `rope.freq_base` :978;
  protocol GEN/GENI/BGEN/BGENI/BSTOP/BYIELD/STOP/PP (:3162-3192,:3420,:3535,:3673);
  no `cudaSetDevice`, no SAVE, no yarn/VLEND (0 grep hits); CMake :892-913 (gfx906
  guard, `SAGUARO_HAVE_QWEN35`) as described.
- History: import 4f780fe71 "Add 'engines/qfn/' from commit 81cdd6a1..." whose tree
  carries `src/qwen35/q36_engine.cu`; HEAD project version 0.1.49.2
  (engines/qfn/CMakeLists.txt:15); `7bc1bbb3e` = upstream 6e38f588a, VERSION 0.1.64,
  engine 4,188 lines (+222), all five named headers + CPU tests present, the
  Q3_K..Q6_K/IQ4_XS widening quoted at :962-968 exactly. All cited commits exist:
  6612542e1, 8bfef49c5, 78c5cbbc2 (tools/qwen35, absent in tree as claimed), 1e13cbc8a,
  cfc7686c0, fb51ae6fb ("Q4_K/Q5_K gate+up, Q5_K down" verbatim), b0f675be7, 93f0f48f1.
- Saguaro-side silence: zero `q36|qwen35` mentions in `saguaro.py`, `setup.py`,
  `serve/*.py`, `tools/card_tests` (grep rc=1); `tools/card_tests` files named by the
  phases all exist; `tools/qwen35/` does not.
- Memory arithmetic self-consistent: 22.5 KB/cell = 11x2x256x2x2 f16, 0.74 GB@32K,
  35.47B params (93.5% experts), per-quant file sizes match the quoted bpw ratios.

## Tests

- Run here: the coder's CPU syntax check of `model_family_test.cpp` only (build, clean).
  No test module of any kind executed - the plan names none.
- Left to the manager (GPU), as in the coder's report and confirmed against
  CMakeLists.txt:892-913: `engines/qfn` CUDA/HIP builds incl. `strata-q36`/`strata-q36ref`
  (all builds but gfx906; arch tiers 61/75, gfx1100/gfx1201); `saguaro-qfn --families`;
  `q36ref` + restored `tools/qwen35/q36_lgcmp.py`; `q36_vision_cmp`; post-P1 card smoke
  (`end_marker.py`, `health.sh`, `cardrun.py`), then `pause.py`, `save_restore.py`,
  `park.sh`, `elastic_start.py`, `p40_sweep.sh` per phase.
