# REPORT-port-route-win

The plan's four items, executed off-card in this worktree (branch `saguaro/q1-port-route-win`), per the plan's
constraints: no GPU work of any kind here (no engine run, no CUDA/HIP test binary, no card query) - GPU code was
built off-card (`-fsyntax-only` against a stub `cuda_runtime.h` under `scratch/`) and the CPU-side tests ran here.
Everything that needs a card is listed at the end for the manager, with the plan's one mortar load spelled out.

Commits, one per part that changed code (item 4's answer is a code audit with no change - see below for why it has
no commit of its own):

| step | commit | what |
|---|---|---|
| 1 | `de548761f3` | the window router (Strata #3476's `STRATA_ROUTE_WIN`) into `engines/qfn` as `SAGUARO_ROUTE_WIN`, every backend, off by default (a gfx906 build keeps its pre-port default) |
| 2 | `d69389cfad` | the hipBLASLt table check: none of the shipped gfx1201 tables loads for Qwen4 on mortar (ROCm 7.1's hipBLASLt 100100), and the QFN loader's magic gate would have refused the tuner's own output: dual-read the `MAYA_` spelling |
| 3 | `6ae9be49c5` | `reasoning_effort: "medium"` on Qwen4 - it already works (the server maps it to the template's `"high"`), pinned end to end |
| 4 | - | the gfx11 `rdna_gr` / `fused_gr` hard-coded-dims audit: nothing hard-coded in this tree, nothing to fix (answered from the code below) |

Two disclosures up front. (a) The plan says the strata-qwen4 README and patch are "here, copy it into your
worktree" - neither `strata-qwen4-README.md` nor `strata-qwen4-0001.patch` is in the worktree. Item 1 was ported
from upstream Strata at `781d7d55a` read through git history (`git show 781d7d55a:engine/...`), which the plan
itself points at ("it is upstream Strata code"), and whose own patch the plan says does NOT contain the router.
Their README's +11 % (RX 9070 XT) / +8 % (RX 7900 XT) numbers are quoted as given in the plan and in
`docs/SETTINGS.md`, not re-verified here. (b) "mortar" (the RX 9070 XT / gfx1201 box, ROCm 7.1.0) is not this
host; everything card-side is reported, not run.

## Item 1 - the window router behind `SAGUARO_ROUTE_WIN` (commit `de548761f3`)

What changed:

- `engines/qfn/include/strata/core/route_window.hpp` (new): the port. `route_window_on()` - the read-once
  `SAGUARO_ROUTE_WIN` gate (off by default; a `SAGUARO_HIP_GFX906` build defaults it on, `=0` the one way off,
  as before the port); `route_window_batched(native_bf16, native_router_fits, route_per_token, n)` - the
  batched path's gate: the native BF16 projections on (`--native`), the native router not taking the
  compiled shape, `SAGUARO_ROUTE_PER_TOKEN` unset; `route_window_resolve` - the startup line's helper.
- `engines/qfn/src/core/layer.cpp`: `moe_route_window` (:497) takes the batched path through
  `route_window_batched` (:502) - the whole verify window's rows in ONE multi-column BF16 projection (the
  same `bf16_gemv` kernel per column) and ONE n-token top-k (the same `router_top10` kernel per row), per
  layer, instead of a launch pair per token. Bitwise the per-token calls by construction.
- `engines/qfn/src/core/verify.cpp`: the verify-window routing call (:2437) - the pre-port gfx906-only
  branch generalized to every backend behind `dec_batch && route_window_on()`.
- `engines/qfn/src/program/generate.cpp` (:5136-5186, `#if !defined(SAGUARO_GPU_METAL)`): the startup line
  the plan asks for, after the native-router enable block, so a run that never proved the router ran cannot
  pass for one that did. It reads `route_window.hpp`'s `route_window_status_of` - the predicate
  `route_window_test` pins - fed with THIS run's inputs: the model's runtime geometry (`g`, `K`; a pruned
  variant differs from the compiled shape), `SAGUARO_DEC_BATCH` (verify.cpp's precondition on both batched
  window branches), and n = 2, the smallest window the batched path takes. On (and taken):
  `saguaro generate: route window: ACTIVE - SAGUARO_ROUTE_WIN, <model> (<model's experts> experts, top-<model's k>), <card> (<gcnArchName | sm_MN>): the verify window's rows route in one BF16 projection + one top-k per layer (moe_route_window), bitwise the per-token calls (route_window_parity)`
  On without the batched path, one line naming why:
  `saguaro generate: route window: SAGUARO_ROUTE_WIN is on but not taken - <SAGUARO_DEC_BATCH=0 ... | the native router takes the model's shape (its multi-row routing runs instead) | the native BF16 projections are off (--native / --native-bf16 set them ...) | SAGUARO_ROUTE_PER_TOKEN is set ...>`
- `engines/qfn/tests/core/route_window_test.cpp` (new), registered in `engines/qfn/CMakeLists.txt`
  (:455-457) next to `splitk_test`: the gate's CPU side (unset / on / one-ish / off / other scenarios;
  run plain and with `-DSAGUARO_HIP_GFX906=1`, rc 0, `route_window_test: ok`).
- `serve/env_switches.py` regenerated (+`SAGUARO_ROUTE_WIN`); `docs/SETTINGS.md` row added (:2426, after
  `SAGUARO_GDNAB_SPLITK`).

Backend reach: the gate and the router are shared C++ (`route_window.hpp`, `layer.cpp`, `verify.cpp`); the
kernels they call (`bf16_gemv`, `router_top10`) are in `strata_kernels`, built for CUDA and HIP alike, and
`--native-bf16` is a backend-neutral flag - so the router compiles and runs on every backend the engine does,
Metal excepted from the startup line only (the card query is CUDA/HIP-specific). On Metal the batched path is
**unreachable because `--native` does not run on Metal**: `--native`'s projection kernel
(`bf16_gemv_fp32_mmvf`) is a stop-the-engine stub there (`metal/src/engine/stubs.cpp:137`), so a --native
Metal run halts long before verify - and the gate has no Metal condition, so were the batched path ever
reached it would not fall back to the per-token calls either: the kernels it needs
(`bf16_gemv_fp32_mmvf_cols`, `router_top10`) are stop-the-engine stubs too (`stubs.cpp:138, 317`), and the
engine would halt with "missing ...". The
parity test `route_window_parity` (`engines/qfn/src/kernels/route_window_parity.cpp`, registered at
`engines/qfn/CMakeLists.txt:1600-1603` under `SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP`) checks the batched
read against the per-token calls bit for bit on a card. Pre-existing, unchanged: it predates this branch
(present at the base `482bf006`, from the subtree import `4f780fe714`), and it exercises the batched kernels'
numerics - not the new gate or the `verify.cpp` / `generate.cpp` integration. The new code's only CPU test is
`route_window_test.cpp` (the gate predicate, the read-once wiring, and - since the H1 review fix - the
startup line's `route_window_status_of`).

Tests run here (off-card): `route_window_test` plain and `-DSAGUARO_HIP_GFX906=1` (rc 0);
`-fsyntax-only` (stub `cuda_runtime.h`) on `verify.cpp`, `layer.cpp`, `generate.cpp` (rc 0, no warnings at
the edited regions); `serve.test_legacy_env_warn` (13 OK), `tools.test_repeatable_switches` (5 OK),
`tools.test_settings_doc` (5 OK).

Note: `SAGUARO_ROUTE_WIN` is deliberately NOT added to `tools/test_repeatable_switches.py`'s scan - that scan
covers `engines/qfn/src` only and the switch is read in `include/` (like `SAGUARO_GRID_PAD`).

One expectation to set for the card test, from the code: on a stock native-shaped model (Qwen4-35B-A3B's
256x8, Flash-Next's 512x10 - both the compiled shapes) the native router's own multi-row launch takes the
window, so the switch reports `on but not taken - the native router takes the model's shape`. `ACTIVE` - and
the win - needs a router the native one does not take: any `(n_expert, k)` but the compiled shape's, a pruned
Coder's fewer experts say - the startup line reads the model's runtime geometry (the H1 review fix), so a
pruned Coder's `--native` run prints `ACTIVE`. That is the geometry upstream measured on, and the geometry
the A/B below should use for the decode/read numbers; on stock Qwen4 the byte-equality holds trivially and
the startup line is the proof the switch resolved.

## Item 2 - the hipBLASLt table for Qwen4 on mortar (commit `d69389cfad`)

Findings, from the code and the shipped tables:

1. **Nothing loads on mortar today.** mortar's ROCm 7.1.0 reports hipBLASLt 1.1.0 = version `100100`
   (`hipblasLtGetVersion`; `docs/DIVERGENCE.md:766`, `CHANGELOG.md:328`). The shipped gfx1201 tables are
   `tools/hip/gfx1201-hipblaslt-100202.txt` (ROCm 7.2.4) and `tools/hip/gfx1201-hipblaslt-100500.txt`
   (ROCm 10 nightly) - the loader gates on the exact version, so neither loads on 100100, for any model.
2. **Even at a matching version, their shapes are not Qwen4's.** The two tables carry Flash-Next's
   projection families (K = 2560 / 10240 / 6144 / 640 / 320; N = 10240 / 12288 / 6144 / 2560 / 640 / 320 /
   512 / 128 / 48 / 1). Qwen4's prompt shapes are `{8192,2048}, {4096,2048}, {2048,4096}, {256,8192}`
   (N,K), ldy = N, bf16 + f16 - `engines/qfn/include/strata/prefill/gemm_autotune.hpp` `sweep_shapes`
   (:291-296), the authoritative list. The lookup is exact on (type, N, K, ldy); only T is bucketed
   (`hipblaslt_tuning.hpp` `closest`, :116-129, nearest bucket, smaller on a tie) - so a table without
   Qwen4's (N, K) rows cannot serve Qwen4 whatever its T buckets.
3. **The loader would have refused the tuner's own output.** `tools/hip/tune_hipblaslt.cpp` writes
   `MAYA_HIPBLASLT_TUNING_V1` (:426); the QFN loader gated on `STRATA_HIPBLASLT_TUNING_V1` only. Fixed by
   the dual-read (docs/design/arch14/legacy-names.md's rule: the tables on disk carry the old spelling).

What changed (`d69389cfad`): `engines/qfn/src/prefill/hipblaslt_tuning.hpp` - `load()` accepts both magics
(:47-53; the arch-family and version gates, and the per-solution runtime gate in `prefill/gemm.cu`, are what
keep a wrong table from running, not the spelling);
`engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp` - the magic dimension added (both spellings
load, an unknown magic is refused; 18 cases, 0 failures);
`engines/qfn/strata_control/hipblaslt_tuning.py` - `header_ok` and its messages accept both;
`docs/SETTINGS.md` - the `SAGUARO_HIPBLASLT_TABLE` row (:2449) extended with the dual-read and the version
numbers.

Tests run here: `tuning_header_arch_family_test` rebuilt off-card and run (18 cases, 0 failures, rc 0);
`serve.test_legacy_env_warn` (13 OK), `tools.test_repeatable_switches` (5 OK), `tools.test_settings_doc` (5 OK).

**The card work this leaves for mortar** (~2-5 min of card time - under the plan's ~10-min bar, so per the
plan no heads-up is needed first):

- Build the tuner: the top-level `tune_hipblaslt` target (`CMakeLists.txt:1039-1040`, needs a HIP build with
  hipBLASLt), or standalone - the file is self-contained (HIP/hipblas/hipblaslt headers only):
  `hipcc -O2 tools/hip/tune_hipblaslt.cpp -o tune_hipblaslt -lhipblas -lhipblaslt`
- Run Qwen4's shapes at the two T buckets the shipped tables use (4096 / 8192; heavy first - the clock ramp):
  `./tune_hipblaslt --shape 8192,8192,2048 --shape 8192,4096,2048 --shape 8192,2048,4096 --shape 8192,256,8192 --shape 4096,8192,2048 --shape 4096,4096,2048 --shape 4096,2048,4096 --shape 4096,256,8192 --tuning-out gfx1201-hipblaslt-100100.txt`
  (`--shape T,N,K`; each adds f16 + bf16 at ldy = N - the sweep's ldy = n.)
- Verify it loads: `SAGUARO_HIPBLASLT_TABLE=on` (on gfx1201 "auto" never uses a table - the answers can
  differ in the last digits from plain hipBLAS - so the A/B below keeps `TABLE=on` in both arms) and
  `SAGUARO_HIPBLASLT_VERBOSE=1`; the startup line `prefill gemm: hipBLASLt tuning enabled` is the proof.
- The generated file follows the shipped naming (`tools/hip/gfx1201-hipblaslt-100100.txt`); the loader's
  arch-family gate accepts the gfx1200/gfx1201 siblings (an R9700 under `HSA_OVERRIDE_GFX_VERSION=12.0.0`
  reports gfx1200 and still loads its own calibration). Whether to commit it to `tools/hip/` is the
  manager's call (open question below).

## Item 3 - `reasoning_effort: "medium"` on Qwen4 (commit `6ae9be49c5`)

The answer is **yes, it already works** - Qwen4-35B-A3B's template (`tools/qwen4/chat_template.jinja`, and
Qwen's own `tokenizer-compat` one) knows xhigh / high / low / off only and raises on any other level (the
HTTP 400 upstream returned), but in this tree the client's word never reaches the template:

- Every server entry maps first: `openai_to_messages` runs the request's `reasoning_effort` (and the
  Responses-style `reasoning.effort`, and `chat_template_kwargs.reasoning_effort`) through `effort_kwargs`
  (`serve/frontend.py:731`), whose `EFFORT` table sends `"medium"` to the level `"high"`; the Anthropic
  path (`output_config.effort`) the same (`:807`).
- Qwen4's own mapping closes it: `QWEN4_EFFORT` (`serve/frontend.py:48` - low->low, medium->high,
  high->high, xhigh->xhigh, max->xhigh) applied in `_qwen4_kwargs` (`:146`) for both the jinja `render()`
  and the segment encoder (`qwen4_segments`), so the template and `Qwen4ChatEncoder` (whose
  `SUPPORTED_REASONING_EFFORTS` is xhigh/high/low/off) only ever see one of theirs.
- Documented already: `docs/MODELS.md`'s Qwen4 section (:455-457 - "the levels are xhigh / high (its
  default) / low / off - every client's word maps onto them (`max` is xhigh, `medium` high, `none` / `off`
  thinking off)").
- Unit-pinned already: `serve/test_qwen4_frontend.py` `test_levels` (every client spelling reaches the
  template as one of its own levels).

What changed: the fixtures' end-to-end cases cover off / high / low but not medium, and the plan's question
was precisely about the server path - so `Serving.test_medium_end_to_end` was added: `"medium"` sent as the
request's `reasoning_effort` and inside `chat_template_kwargs` through `openai_to_messages` +
`Service.prepare`, checking the rendered prompt says `Reasoning effort is set to high.`. Tests run here:
`serve.test_qwen4_frontend` - 15 tests OK (offline, no GPU).

## Item 4 - gfx11 `rdna_gr` / `fused_gr`: hard-coded Flash-Next dimensions? (no commit - nothing to fix)

The plan: "does our rdna_gr / fused_gr path have Flash-Next dimensions hard-coded (their item 3: NaN drafts
on gfx11)? Answer from the code; fix if so (compiled geometry), with a test." The answer from the code is
**no**, on two grounds - the file with the bug is not in this tree, and our own path is already compiled
geometry. No fix, no test; per the plan's "commit per part" this part therefore produces no commit of its
own, and this section is its deliverable.

1. **`rdna_gr` is not in this tree at all.** The feature (the gfx11 split-K persistent fused read,
   `STRATA_GR_RDNA=1` / `STRATA_HIP_FAST_DEC=1`, `engine/src/kernels/cuda/rdna_gr.cu`) lives only on
   unmerged branches - the `rel-02261e` lane: `34c5ec6642` / `da92a291ef` "rdna_gr: geometry from
   geometry.hpp, checked against the plain read", `0ba9b92616` / `9ca63e5d69` the q8_cnt guards,
   `8c8a5956dc` the Strix Halo merge. `git merge-base --is-ancestor 8c8a5956dc HEAD` says not in our
   history; `git grep rdna_gr` at HEAD finds nothing.
2. **Upstream's bug class, for the record** (`da92a291ef`'s before-state): `rdna_gr.cu` carried
   `constexpr int N = 2560, HC = 4, D = N * HC, LR = 320` and `uint4 w[10]` (10 = 320/32) - Flash-Next's
   shape baked into the kernel; on Qwen4's geometry (LR = 256) the up read walks off the row (their NaN
   drafts on gfx11). Their fix took the dims from `geometry.hpp`, added static_asserts, and added a
   tolerance-based `rdna_gr_check` with a `g_gr_off` per-card fallback (their read is split-K, not bitwise).
3. **Our `fused_gr` path cannot carry that bug class.** `engines/qfn/src/kernels/cuda/fused_gr.cu` is a
   per-shape TU (`SAGUARO_KGEO_TU`; `fused_gr_qwen4.cu` is the second copy, "compiled for Qwen4-35B-A3B's
   shape"): `N = KG::kN` (2560 Flash-Next / 2048 Qwen4), `HC = KG::kHC`, `LR = KG::kLR` (320 / 256),
   `D = N * HC`, with static_asserts on the tiling invariants (:34-40) - `kernel_geo.hpp`'s `Shape<Q4>` is
   exactly the "compiled geometry" mechanism the plan names, already in place.
4. **The plain read and the native gr path are geometry-parameterized too.** `gr.cu`,
   `native_gr_norm.hpp`, `native_gr_postops.hpp`, `gr.hpp`: zero dimension literals outside comments
   (comment-stripped grep for 2560 / 10240 / 320 / 2048 / 640 / 8192 - no hits); geometry arrives as
   runtime `GrShapes` (`gr_workspace_init` / `gr_read` / `gr_write`). Launch sites pass the GGUF's own
   geometry: `layer.cpp:4206-4207` `fused_gr_supported(g.n_embd, g.hc, g.hc_lr)`.
5. **The upstream safety net has a stronger counterpart here.** `fused_gr_check` runs once per card
   (`verify.cpp:850`) and every multi-read variant must be bitwise the plain read to be selected (the
   explicitly-not-bitwise persistent read is gated by its own one-shot init check, `fused_gr.hpp:95-101`).
6. **The q8_cnt null-deref family** (`0ba9b92616`, Strix Halo: `rdna_gr_read_multi` dereferencing a null
   `q8_cnt` under `qfuse_hc_local`) is guarded in our `fused_gr_read_multi`: `q8 = q8_cnt != nullptr &&
   every q8_mixed != nullptr`, else all `q8_mixed` cleared (`fused_gr.cu:2354-2357`), and every
   `gr_q8_tail` call site is gated by `q8_mixed != nullptr` (:446, :548, :1547, :1910, :2253). Their
   `!rdna_gr_enabled()` clause exists only because their rdna read bypassed that guard; no counterpart here.

If the `rel-02261e` lane (rdna_gr + the Strix Halo work) ever merges into our base, item 4's answer should
be re-checked against the merged `rdna_gr.cu` - their geometry fix and q8_cnt guards would then be in scope
(open question below).

## The card loads for the manager

1. **The plan's one mortar load** (Qwen4-35B-A3B on the RX 9070 XT): greedy, `SAGUARO_HIPBLASLT_TABLE=on`
   in BOTH arms (table on/off is not bitwise - last-digit differences - so the byte-equality must be
   measured with the table on in both), `SAGUARO_ROUTE_WIN=0` vs `=1`, outputs byte-equal, decode + reads
   tok/s recorded for both arms. On stock Qwen4-35B-A3B the `=1` arm prints
   `route window: SAGUARO_ROUTE_WIN is on but not taken - the native router takes the shape (its multi-row
   routing runs instead)` (256x8 IS the compiled shape) - that line is the startup proof the plan's item 1
   asks for, and the byte-equality holds trivially. For the ACTIVE path and the real decode/read numbers,
   run the same A/B on a pruned Coder (a `(n_expert, k)` the native router does not take) - the geometry
   upstream measured on (+11 % on this very card, per their README as quoted in the plan).
2. **The tuner run** (item 2's recipe above) -> `tools/hip/gfx1201-hipblaslt-100100.txt`; then repeat load
   1 with the table in place (`TABLE=on` still - "auto" never uses a table on gfx1201).
3. **The T4 arm** - the router IS backend-neutral (shared-C++ gate + router, `bf16_gemv`/`router_top10`
   built for CUDA too, `route_window_parity` registered under `SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP`):
   `ctest -R route_window_parity` on the T4 build; and if the T4 box runs Qwen4 with `--native` (the native
   BF16 projections on), the same ROUTE_WIN 0/1 byte-equal A/B + the startup line there.
4. **Owed GPU tests**: `route_window_parity` (CUDA + HIP builds), `route_window_test` and
   `tuning_header_arch_family_test` under ctest (run here standalone, rc 0, but not via ctest),
   `hip_prefill_hipblaslt_gemm` (the table load path), and the tuner run itself.

## Open questions

- The strata-qwen4 README + patch the plan references are not in the worktree (disclosed above); if they
  carry anything beyond what `781d7d55a` and the plan state, item 1's port should be re-read against them.
- Whether to commit the generated `gfx1201-hipblaslt-100100.txt` to `tools/hip/` (naming follows the
  shipped convention).
- The `rel-02261e` rdna_gr lane is unmerged; if it lands, re-check item 4 (above).
- gfx906 builds keep the window router ON (their pre-port default; `SAGUARO_ROUTE_WIN=0` is the only way
  off) - recorded in the `docs/SETTINGS.md` row; if the manager would rather flip that default too, it is a
  one-line change in `route_window.hpp`.