# REPORT - N1: Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B roadmap (saguaro/q1-n1-qwen36-35b)

Planning task per `PLAN-n1-qwen36-35b.md`: read the code, decide path A vs B with
evidence, write `ROADMAP-q36.md`. No engine code, no GPU touched, no model downloads.

## What changed (2 commits)

1. `7c15ed97c` - evidence. `ref/q36-notes.md` (new): the qwen35moe vs qwen4exp
   hparams/tensor diff taken from in-tree sources; the q36 engine inventory against the
   parity list; the newer q36 snapshot found in git history; memory estimates; the
   Ornith assessment. Vendored four pinned-SHA llama.cpp specs into
   `ref/upstream-llama.cpp/` (`qwen35moe.cpp`, `qwen4exp.cpp`, `qwen35.cpp`,
   `qwen3next.cpp`) + tabled them in that dir's README. The fetch used the exact
   curl recipe that `ref/upstream-llama.cpp/README.md` itself prescribes, at the SHA
   that README pins - the only network use in the run.
2. `38f0cbd7c` - `ROADMAP-q36.md` (new): the decision, the phases P0-P7 each with its
   card test, the Ornith scope, the memory-fit table, risks, open questions.

## Decision

**Path B** - finish the q36 engine (`engines/qfn/src/qwen35`, 5.3K lines, already built
and already reached by the family switch at the top of `main()` for any qwen35moe file)
and wire it into Saguaro - rather than path A (qwen35moe on the Flash-Next core). The
plan expected A "unless the diff shows a real blocker"; the diff does:

- qwen35moe is 2048-dim / 40 layers (+1 in-file NextN MTP) / 16 heads / dense attention
  / plain pre-norm / 512-wide experts vs the compiled 2560 / 48 / 24 / QSA+DSA /
  hyper-connections / 640. Every *bolded geometry field* is refused at load by
  `compiled_geometry_mismatch()` by design (expert count and top-k are deliberately
  run-time sizes, `family_layout.hpp:103`, and the check has no PLE field, `:113-133`),
  and 12 CUDA kernel files pin the compiled
  shape with a `static_assert` against `kCompiledGeometry` (0 of the 23 Metal kernels
  reference that header, and there is no separate HIP kernel tree - CMake builds the
  CUDA sources for HIP). The Flash-Next driver
  (26.9K-line `generate.cpp` + session/mtp/verify/native_*) assumes HC/QSA/PLE and the
  folder drafter. llama.cpp's own qwen4exp graph is marked "pending reimplementation -
  do not use as a reference", and upstream itself built q36 "beside" Flash-Next so its
  identity gate cannot move. Basalt's cheap `adapter.cpp` runs on a runtime-shaped,
  Blackwell/NVFP4-only core - not transferable evidence about this tree.
- Path B's gaps are per-feature and each maps to an existing card test: SAVE/RESTORE
  (P2, `save_restore.py`/`park.sh`), pause on READY (P3, `pause.py`), YaRN + elastic to
  1M (P4, `elastic_start.py`), picture defaults + encoder lending (P5), drafting beyond
  MTP-greedy (P6), Saguaro-side family/catalog/serve/docs (P1), card matrix (P7), and a
  P0 intake of Strata 0.2.24's newer q36 first.
- Ornith-1.5-35B-A3B (same arch, plain quants): catalog/types only on top of P1; its
  plain-quanted 1-D tensors are a second reason to take the newer q36 copy (it widens
  Q3_K..Q6_K/IQ4_XS `ssm_alpha/beta`, which our 0.1.49 copy refuses).
- The plan's "ALSO" (PolyStrata's `engine/src/poly` as a third port-from source) is
  checked against every phase from its in-tree copy `ref/polystrata/` (fix pass):
  strata-poly is a second beside-engine of its own - no bearing on A vs B, nothing
  proven there for pause or YaRN - but its park/spill conversation design (P2), its
  measured P40/T4/RDNA and two-card paths (P7/P8) and its quant + Ornith catalog facts
  (P1) are per-phase references (`ROADMAP-q36.md` "ALSO" section, `ref/q36-notes.md`).

## Files

- new: `ROADMAP-q36.md`, `ref/q36-notes.md`,
  `ref/upstream-llama.cpp/{qwen35moe,qwen4exp,qwen35,qwen3next}.cpp`
- edited: `ref/upstream-llama.cpp/README.md` (two table lines)
- scratch (gitignored): fetched copies + probe files under `scratch/`

## Tests run

- **Run: none.** This plan names no test modules (docs-only), and the harness rule is to
  run only plan-named tests - so no test binary of any kind was executed. No GPU, no
  engine, no nvidia-smi, no cmake invocation.
- Build checks (compile only, CPU): `g++ -std=c++17 -fsyntax-only -I engines/qfn/include
  engines/qfn/tests/core/model_family_test.cpp` -> clean. This is the CPU unit test that
  pins the guards/geometry/layout facts the roadmap quotes; CMake builds it under
  engines/qfn.

## GPU tests left to the manager

- `engines/qfn` build incl. `strata-q36` / `strata-q36ref` (every GPU build but gfx906),
  and the tiers as build flags: `CMAKE_CUDA_ARCHITECTURES=61` / `75` (P40, T4), HIP
  gfx1100/gfx1201.
- `saguaro-qfn --families` prints `qwen4exp qwen35moe`; a qwen35moe GGUF hits the family
  switch (today unmanaged - nothing Saguaro-side starts it that way).
- `q36ref` + `tools/qwen35/q36_lgcmp.py` (KL / top-1 vs llama.cpp) - restore the tools
  from history (6612542e1, 8bfef49c5, 78c5cbbc2) first.
- `q36_vision_cmp` (picture rows vs llama.cpp, `--dump-ngl` for oversize files).
- Once P1 lands: `tools/card_tests/end_marker.py`, `health.sh`, `cardrun.py` smoke on
  `q36` configs; later `pause.py`, `save_restore.py`, `park.sh`, `elastic_start.py`,
  `p40_sweep.sh` per the roadmap's phase table.
- CPU-only ones the manager may also want run: `model_family_test`,
  `python -m unittest serve.test_q36_config` run with cwd `engines/qfn` (the module lives
  at `engines/qfn/serve/test_q36_config.py`, so the dotted name only resolves from there;
  Strata server side), `qwen35_sampling_test`.

## Open questions

1. What Strata main **0.2.24**'s `engine/src/qwen35` adds beyond the two snapshots in
   this worktree (ours 0.1.49.2; `engines/hy4` @ 7bc1bbb3e = upstream 6e38f588a, 0.1.64).
   The plan's outside references (`/data/llm/ref/strata-main`, `/data/llm/ref/basalt`,
   `/data/llm/llama.cpp-latest`) sit outside this worktree and this run's rules refuse
   them; the A/B decision rests on in-tree evidence and stands on its own, but P0 should
   re-check 0.2.24 first.
2. Published-file facts to read from GGUF metadata at download time, not assumed here:
   Qwen3.6 UD quants' `nextn_predict_layers` + YaRN/rope keys + trained length; Ornith's
   MTP presence, chat template, and license; whether its quants include IQ forms (the
   native-expert kernel commit covers Q4_K/Q5_K gate+up, Q5_K down only).
3. `ref/` is ignored by the shared repo's `.git/info/exclude`; the new notes/specs were
   `git add -f`-ed, matching how the existing tracked `ref/` files got there. If ref/ is
   meant to stay untracked, drop that commit's content elsewhere (docs/?).
4. The 2x T4 tier: accept "one card + CPU pool, the other idles" (q36 has no multi-GPU
   path) or fund a layer-split phase - the roadmap leaves it P8-optional.

Constraint notes: all paths relative; no cd, no stash, no pkill/pgrep -f; scratch only
under `./scratch/`; `serve/qfn_engine.py` untouched (never needed); one commit per step;
no Co-Authored-By / session lines.
