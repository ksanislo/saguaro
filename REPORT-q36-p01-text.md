# REPORT - Q36-P01 (Qwen3.6-35B-A3B phases P0 + P1), text lane

Base: `saguaro/q1-q36-p01-text` (from dev `saguaro/dev` @ `c13dfb561`). Plan:
`PLAN-q36-p01-text.md`; design: `ref/ROADMAP-qwen36-35b.md`. Run unattended, CPU only,
no GPU touched, nothing downloaded. Everything below is inside this worktree; command
output and temp files stayed under `scratch/`.

## Bottom line

A bounded, committed **step 1** of P0+P1 shipped. The pieces that do not depend on the
newer engine baseline landed and pass on CPU: the family's llama.cpp comparison tools are
restored, and the q36 driver now refuses the not-yet features cleanly. The server already
runs a `qwen35moe` config (it was wired in the NEW-MODELS-PLAN T0/T1 groundwork), so that
slice of P1 is verified rather than written.

The **literal P0 engine bump (Strata 0.2.24's `engine/src/qwen35`) is blocked in this
worktree** - proven below, not a choice. That single blocker is what holds back the rest
of P1 (the setup catalog / `FAMILIES` integration, the `docs/MODELS.md` / README rows,
and the `ref/types/` loader-types module + its test), because each is either calibrated to
that newer engine or to installer machinery that needs a card run / download to validate.
All of it is listed under "Deferred / blocked" with the concrete reason and the exact
manager follow-up.

## What changed (commits, newest first)

1. `ee6eb6130` **docs(CHANGELOG)** - `CHANGELOG.md`: a 1.2.9 draft note stating honestly
   what landed and what is gated on the 0.2.24 landing.
2. `ecba73c25` **P1 engine** - `engines/qfn/src/qwen35/q36_engine.cu`: the `Serve::run()`
   command dispatch now answers `PAUSE`/`RESUME`, `SAVE`/`RESTORE`/`PARK`/`UNPARK` and
   `ELASTIC` control lines with an honest `ERR <verb>: ... this engine does not run it yet`
   instead of the misleading `expected: GEN` parse error (roadmap P1: "each says 'this
   engine does not run it yet' rather than pretending"). `docs/DIVERGENCE.md`: QFN entry 17
   records it (what/why, where, switch = the existing `SAGUARO_HAVE_QWEN35`/gfx906 gate,
   gain = none, Flash-Next bits untouched).
3. `b48e250e3` **P0 tools** - `tools/qwen35/`: restored the three comparison tools the
   roadmap's gate names, byte-faithful from history (`engines/qfn/tools/qwen35`, deleted by
   the prune `f5ec61040`): `q36_lgcmp.py` (KL / top-1 on two `--dump-full-logits`),
   `q36_vision_cmp.py` (the picture gate), `q36_llama_dump.cpp` (llama.cpp's side of the
   dump). Plus `tools/qwen35/README.md` saying they are manager-run (a T4 build + a
   llama.cpp checkout), never the setup.

## Files touched

- `tools/qwen35/README.md`, `q36_lgcmp.py`, `q36_vision_cmp.py`, `q36_llama_dump.cpp` (new)
- `engines/qfn/src/qwen35/q36_engine.cu` (17 lines: clean protocol refusals)
- `docs/DIVERGENCE.md` (QFN entry 17)
- `CHANGELOG.md` (1.2.9 note)

No file outside this worktree was read or written; `serve/qfn_engine.py` was **not**
touched by hand (the serve change this plan implied was already present, so nothing needed
re-extraction - see "serve is already wired").

## Tests run (CPU only, one at a time) and results

| # | What | Command | Result |
| - | ---- | ------- | ------ |
| 1 | q36 serve config (family) | `tools/run_qfn_serve_tests.py test_q36_config` | OK (4) |
| 2 | family -> API model name | `tools/run_qfn_serve_tests.py test_family_name` | OK (3) |
| 3 | model-card sampling (family) | `tools/run_qfn_serve_tests.py test_model_card_sampling` | OK (6) |
| 4 | rename-layer check | `python -m unittest tools.test_rename_upstream` | OK (37) |
| 5 | Pascal (pre-75) check | `python -m unittest tools.test_check_pre75` + `tools/check_pre75.py <q36 file>` | OK (9) / checker exit 0 |
| 6 | HIP-compat check | `python -m unittest tools.test_hip_compat` + `tools/check_hip_compat.py <q36 file>` | OK (5) / checker exit 0 |
| 7 | README "Runs here on" | `python -m unittest tools.test_readme_models` | OK (1) |
| 8 | engine CPU test (q36 sampler) | `g++ ... src/qwen35/sampling_test.cpp && run` | `269 checks passed` |

Engine **builds** (CPU compile of the q36 translation units; no device, no run):

- `nvcc -std=c++17 -c -arch=sm_75 q36_engine.cu` - clean (warnings only)
- `nvcc ... -arch=sm_75 -DSAGUARO_Q36_CPU_POOL=1 q36_engine.cu` (the hybrid 16 GB-card path) - clean
- `nvcc ... -arch=sm_75 q36ref.cu` - clean; `g++ -fsyntax-only q36_main.cpp` - clean

## serve is already wired (P1, verified not written)

`engines/qfn/serve/server.py` already carries the `qwen35moe` family branch:
`engine_args` (the `vision` section -> `--vision`, the `mtp` draft layer), `parallel_args`
(`parallel: N` -> `--batch N`, cap 8 said out loud), `FAMILY_MODEL_NAMES["qwen35moe"] =
"qwen3.6-35b-a3b"`, and the model-card sampling defaults. `serve/test_q36_config.py`
asserts exactly the roadmap's P1 contract and passes unchanged - so the "serve driver
branch" and "model-card sampling defaults" bullets of P1 need no new code, and
`serve/qfn_engine.py` needs no re-extraction.

## P0 engine bump: blocked, with evidence

`ref/strata-main/engine/src/qwen35/q36_engine.cu` (Strata 0.2.24) does **not** compile
against this tree's include/kernel baseline. `nvcc` stops at the first of nine headers the
0.2.24 driver needs that the worktree does not carry:

```
ref/strata-main/.../q36_engine.cu:28:10: fatal error:
    strata/kernels/q36_prompt_route.hpp: No such file or directory
```

Absent in this tree (`engines/qfn/include/strata/...`): `kernels/q36_prompt_route.hpp`,
`prefill/fused_tile_rule.hpp`, `prefill/own_only_switches.hpp`, `core/volta_forever.hpp`,
`prefill/moe_fused_q36.hpp`, `prefill/mmq_ids_margin.hpp`, `qwen35/context_fit.hpp`,
`qwen35/expert_info.hpp`, `qwen35/hybrid_fit.hpp` (0.2.24's engine grew 3983 -> 5658 lines).
`ref/strata-main` ships only the `qwen35` dir + `docs/QWEN36.md` - not the headers, not the
kernel `.cu` behind `moe_fused_q36` / `q36_prompt_route`, and no `volta_forever` at all
(not even the 0.1.64 snapshot in history `engines/hy4 @ 7bc1bbb3e` has that one). No
downloads are allowed, so it cannot be fetched here.

The two CPU tests 0.2.24 adds do not compile here either:
- `sampling_test.cpp` #4590 calls `strata::qwen35::penalty_history_start` and
  `strata::kernels::penalty_counts_prompt` - **0 references** anywhere in this tree;
- `q36_metadata_test.cpp` includes `strata/qwen35/context_fit.hpp` and `hybrid_fit.hpp`
  (both absent).

Consequences (why the bump is a manager run, not a local edit):
1. It needs the **whole 0.2.24 engine tree** (headers + kernel sources), not just the
   `qwen35` dir.
2. Its routed-expert type widening lives in **shared** `src/kernels/cuda/iq_kernels.cu`
   (`STRATA_GU_FMTS` / `STRATA_D_FMTS`), which Flash-Next also compiles - moving it is the
   identity-gate change the roadmap explicitly refuses for this release. The `ref/types/`
   loader sets (`EXPERT_GATE_UP` / `EXPERT_DOWN`) already encode that widening (they carry
   types the in-tree 0.1.49 source does not), which is why the loader-types test is deferred
   too.

What was kept, per the plan's "keep our rename layer, `--families` + gfx906 guard":
the in-tree engine is 0.1.49 + the rename layer (verified: base `81cdd6a1` -> ours is 100%
`STRATA_*`->`SAGUARO_*` + `strata part:`->`saguaro part:` log renames, no logic edits); the
`SAGUARO_HAVE_QWEN35` define and the `if(NOT SAGUARO_HIP_GFX906)` guard in
`engines/qfn/CMakeLists.txt` (lines ~900-915) and the `strata --families` family switch are
untouched.

## Deferred to the manager / later briefs (with the concrete reason)

1. **Land Strata 0.2.24 `engine/src/qwen35`** (rename layer + `--families` + gfx906 guard
   kept) - needs the full 0.2.24 engine tree on a box that can compile CUDA sm_61/sm_75 and
   HIP. Until then the q36 engine stays 0.1.49.
2. **Setup catalog + `FAMILIES` integration** (`tools/maya_quants.py`,
   `tools/qfn/download.json`, `saguaro.py` `FAMILIES`/`FAMILY_SHOWN`/model-list,
   `family_target`/`exe_for_target`, download manifest, config writing) and the **docs rows**
   (`docs/MODELS.md` section + "at a glance", README "Runs here on"). Deferred because
   (a) they are validated by the download/build/setup flow, which needs a card and a
   download this lane cannot run; and (b) the doc/catalog tests enumerate the exact model
   set (`test_models_doc.py` asserts `len(MODEL_NAMES) == len(maya.FAMILIES)`,
   context-menu and platform-gate asserts; `test_readme_models` needs a row per family) -
   adding a family without the installer wiring turns those red. They belong with the card
   run that gives the `docs/SPEEDS.md` numbers.
3. **`ref/types/` loader-types layer** - `engines/qfn/strata_control/q36_types.py` +
   `ornith_types.py`, `setup.py OWN_PATH_FAMILIES["qwen36"/"ornith"]`, and
   `tests/terminal/test_q36_types.py`. Deferred because the routed-expert sets are the 0.2.24
   widening (item 1), so "keep these sets equal to the CUDA source text" cannot hold against
   the in-tree 0.1.49 engine. (`MATRIX`/`native_mmvq_supported` already match exactly; the
   `q36_types` `.types.json` fixtures under `ref/types/` are ignore-only and would need to
   be committed as testdata.)

## GPU / card tests for the manager (this lane ran none)

From the roadmap's P0/P1 card tests, plus the engine tiers the build cannot cover here:

- **CUDA sm_61 build** - this box's `nvcc` is 13.1, which **dropped Pascal**
  (`-arch=sm_61: Unsupported gpu architecture`). Needs a CUDA 12.x toolkit. sm_75 compiled
  here; sm_61 did not.
- **HIP build (RX 9070 XT / RDNA)** - no ROCm/`hipcc` on this box; not attempted.
- `saguaro-qfn --families` on a T4 build (the family switch says q36 is compiled in).
- `q36_lgcmp.py` before/after (text + KL vs the 0.1.49 engine within its own noise) -
  `tools/qwen35/`.
- `tools/card_tests/end_marker.py` + `health.sh` on the RX 9070 XT (hybrid), and the first
  KL/top-1 gate vs llama.cpp on a T4 (roadmap P1 card test).
- Later phases' gates the refusals now anticipate: `save_restore.py` / `park.sh` (P2),
  `pause.py --mode answer|read` (P3), `elastic_start.py` (P4).

## Open questions

1. The 0.2.24 bump needs the **full** upstream engine tree (headers + `moe_fused_q36` /
   `q36_prompt_route` / `volta_forever` kernel sources), not the `qwen35` dir alone that
   `ref/strata-main/` carries. Confirm the manager has the complete 0.2.24 checkout to
   intake from.
2. The routed-expert widening touches shared `iq_kernels.cu`. Does landing 0.2.24 for q36
   require re-validating Flash-Next's identity gate (the q36_lgcmp KL is q36-only and would
   not catch a Flash-Next regression)? Suggest a Flash-Next KL/bit check in the same card
   run.
3. Should the `ref/types/*.types.json` loader fixtures be committed as
   `tests/terminal/testdata/q36_types/` (the page_load `*.log` precedent) so the types test
   is clone-safe once item (3) above lands?
4. Ornith-1.5-35B: the roadmap says verify `nextn_predict_layers`, the chat template and the
   `rope` keys from GGUF metadata at download time (its `.types.json` are in `ref/types/`);
   confirm the catalog rows take the published plain-quant file list (Q4_K_M..Q8_0), not a
   guess.
5. Is the q36 engine already shippable for a text-only run by pointing at one's own GGUF
   (serve is wired, engine routes `qwen35moe`), making an "own files" preview path
   worthwhile before the full download catalog + card matrix (P7)?
