# REVIEW-RESULT-port-route-win (second pass, post-fix)

Verdict: **MERGE-WITH-NITS**

Scope: `git diff 482bf006e05f4410fa4501245d7d1528f2b0156d..HEAD` (10 commits: the four plan steps `de548761f3` /
`d69389cfad` / `6ae9be49c5` / `d8b1970f35`, the five review fixes `c91356c97e` / `abd9f4655c` / `cdbf58ba72` /
`0a52e814ae` / `df41e16abe` + `df657db530`, and `5d638dfd30` FIX-REPORT.md) against PLAN-port-route-win.md,
REPORT-port-route-win.md and FIX-REPORT.md. This pass reviews the fixed HEAD and re-verifies every finding of the
first review (verdict FIX-FIRST, H1 the startup line) - H1 is fixed and verified below, so the blocker is lifted.
Read-only review, no code edited; off-card throughout (no GPU of any kind touched). Every test the report names was
re-run here, one at a time, and every count reproduces (list at the end).

## The checklist, item by item

### Correctness - sound; the port is faithful to upstream and the H1 fix is exact

- **Port fidelity.** The gate's semantics match upstream Strata at `781d7d55a` read from this repo's own history:
  `route_window_resolve` (`engines/qfn/include/strata/core/route_window.hpp:27-33`) is the upstream `route_window_on()`
  lambda's logic verbatim (`781d7d55a:engine/src/core/verify.cpp:310-319`: gfx906 `v == nullptr || v[0] != '0'`,
  else `v != nullptr && v[0] == '1'`), and verify's new branch (`engines/qfn/src/core/verify.cpp:2429`) mirrors
  upstream's `else if (dec_batch && route_window_on())` (`781d7d55a:engine/src/core/verify.cpp:2672`). The batched
  path itself is unchanged from the base: `moe_route_window` at base `482bf006` already carried this tree's
  `native_router_geo_fits` generalization over upstream's hard-coded `512 && 10`
  (`git show 482bf006:engines/qfn/src/core/layer.cpp:496-505`), and the port's only layer.cpp change is lifting the
  gate into `route_window_batched` (`engines/qfn/src/core/layer.cpp:500-505`) - `!batched || n == 1` and
  `!route_window_batched(..., n)` are the same predicate for every n >= 1 (the n == 0 edge is covered in I3).
- **H1 (the prior review's FIX-FIRST) is fixed exactly.** The startup line (`engines/qfn/src/program/generate.cpp:5136-5186`)
  now reads THIS run's inputs through the shared pure predicate `route_window_status_of`
  (`engines/qfn/include/strata/core/route_window.hpp:71-82`), and each input was checked against the runtime code
  it must mirror:
  - `fits` (`generate.cpp:5152-5153`) is `native_router_enabled() && native_router_geo_fits(g.n_expert, K)` -
    verify's own predicate (`engines/qfn/src/core/verify.cpp:2389`, `NE = g.n_expert` at :1409, `K = ss.k` at
    :1407) on the same values: `ver.init(wt, g, ss, ...)` (`generate.cpp:12419`) passes the same `g`, and
    `session_init(g, o.max_context, K, ...)` (`generate.cpp:6727`) sets `ss.k` from the same `K`; neither `g` nor
    `K` is touched between the geometry load (`generate.cpp:4784`) and the line (swept :4790-5136 for assignments -
    none). A pruned Coder's runtime geometry now decides, not the compiled shape's, so the pruned-Coder `--native`
    run - the report's ACTIVE arm - prints ACTIVE.
  - `dec_batch` (`generate.cpp:5147`) is the identical lambda to verify's (`engines/qfn/src/core/verify.cpp:1421`).
  - `native_bf16` is `o.native_bf16`, the same value `layer_set_native_bf16` stores into the global the batched
    gate reads (`generate.cpp:5128` -> `engines/qfn/src/core/layer.cpp:231`); `per_tok` uses the same
    `getenv(...) != nullptr` test as the gate (`layer.cpp:504`).
  - The ordering matches verify's branch order (native multi-row needs no projections flag, so `kNativeRouterFits`
    precedes `kNoNativeBf16`), and the test pins `kActive == win_on && dec_batch && route_window_batched(...)`
    over all 32 input combinations (`engines/qfn/tests/core/route_window_test.cpp:104-110`) - the line and the
    gate cannot drift.
  - The ACTIVE line prints the model's counts (`g.n_expert`, `K`, `generate.cpp:5168-5172`) and the CURRENT device
    (N2 fix: `cudaGetDevice` at `generate.cpp:5158`, after `SAGUARO_PRIMARY_DEVICE`'s `cudaSetDevice` at
    `generate.cpp:4617-4630` - verified earlier in main).
  - `--repeatable` cannot desync the line: `apply_repeatable` runs at `generate.cpp:4212`, before the line, and
    pins nothing the line reads (no DEC_BATCH/ROUTE_WIN/router/native entries in it).
- **The dual-read (item 2) is correct.** `load()` accepts both magics and nothing else
  (`engines/qfn/src/prefill/hipblaslt_tuning.hpp:47-56`); the arch-family and version gates below it gate both
  spellings alike (test output: `MAYA_` 100202-vs-100500 refused on version, gfx1100-vs-gfx1201 refused on
  family, `STRATA_HIPBLASLT_TUNING_V2` refused outright). The Python mirror is faithful
  (`engines/qfn/strata_control/hipblaslt_tuning.py:40-42,67-75,108-109,140-141`). The finding behind it re-verifies:
  mortar's ROCm 7.1.0 = hipBLASLt 100100 (`docs/DIVERGENCE.md:766`, `CHANGELOG.md:328`), the shipped gfx1201
  non-glm tables are 100202/100500 only (`tools/hip/gfx1201-hipblaslt-{100202,100500}.txt`, both `MAYA_` magic;
  the 100100 file present is `-glm-`, which the loader's name regex `^(gfx[0-9a-f]+)-hipblaslt-(\d+)\.txt$`
  (`hipblaslt_tuning.py:43`) does not match), their rows carry Flash-Next's (N,K) families and not Qwen4's
  (`gemm_autotune.hpp` `sweep_shapes` `qwen4_shapes` = {8192,2048}/{4096,2048}/{2048,4096}/{256,8192},
  `engines/qfn/include/strata/prefill/gemm_autotune.hpp:296`; lookup exact on (type,N,K,ldy), T nearest-bucket,
  `hipblaslt_tuning.hpp:116-129`), and `tools/hip/tune_hipblaslt.cpp:426` writes the `MAYA_` spelling the old
  loader would have refused. "auto" never uses a table on gfx1201 (`hipblaslt_tuning.py:28-35,217`,
  `AUTO_ARCHS = ("gfx1151",)`) - the report's TABLE=on-both-arms protocol is right.
- **Item 3's answer is right.** `EFFORT["medium"] = "high"` (`serve/frontend.py:299-300`) via `effort_kwargs`
  (`:330-345`) at both entry points (`:731` request/reasoning.effort, `:733-737` chat_template_kwargs; Anthropic
  `output_config.effort` `:801-807`), then `QWEN4_EFFORT` (`:48`) in `_qwen4_kwargs` (`:138-152`) for both the
  jinja render and `qwen4_segments`; Qwen4's template raises on anything beside xhigh/high/low/off
  (`tools/qwen4/chat_template.jinja:99-100`) and `Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS` matches
  (`serve/qwen4_encoding.py:127`). Documented at `docs/MODELS.md:455-457`. The new end-to-end test passes
  standalone and in the module (15 OK).
- **Item 4's audit re-verifies.** `rdna_gr` appears nowhere in the tree but the report's own text (`git grep`);
  `8c8a5956dc` (the Strix Halo merge) is not an ancestor of HEAD; `fused_gr.cu` is compiled geometry with the
  tiling static_asserts (`engines/qfn/src/kernels/cuda/fused_gr.cu:34-40`, `KG::kN/kHC/kLR`), the q8_cnt guard is
  there (`:2353-2357`), the launch site passes the GGUF's geometry (`engines/qfn/src/core/layer.cpp:4206-4207`),
  `fused_gr_check` runs once per card (`engines/qfn/src/core/verify.cpp:850`) and the persistent read is gated by
  its own one-shot init (`engines/qfn/include/strata/kernels/fused_gr.hpp:95-101`). Nothing hard-coded, nothing to
  fix - the no-commit answer stands.

### Behaviour with the feature OFF - unchanged, byte-identical

- Non-gfx906, `SAGUARO_ROUTE_WIN` unset (the default): `route_window_on()` is false
  (`route_window.hpp:34-45`), verify's branch at `:2429` is never taken, and the pre-port code had no such branch
  for this build - the control flow falls to the same `else` per-token loop as before
  (`engines/qfn/src/core/verify.cpp:2443-2456`). The startup line stays silent (`kSwitchOff`,
  `generate.cpp:5173`). `moe_route_window` has exactly one caller (`verify.cpp:2437`), so the layer.cpp gate
  change is unreachable with the switch off.
- gfx906 builds keep the pre-port default ON (`route_window.hpp:36-44`; the branch was compiled in and taken
  there since `b18278ce7e` - commit verified present), so a default gfx906 run takes the same branch as before
  the port; `SAGUARO_ROUTE_WIN=0` is the one way off, and the opt-out lands on the pre-window per-token path.
  Upstream's own default is identical (`781d7d55a:engine/src/core/verify.cpp:308-319`).
- The hipBLASLt dual-read: a `STRATA_`-spelled table behaves exactly as before (first-accepted list); a
  `MAYA_`-spelled table now loads where the old loader refused it - the intended fix, gated below the magic by
  the arch-family and version gates and by the per-solution runtime gate.
- `serve/env_switches.py` (+1 line) only widens the server's known-switch set (legacy-name warning); no server
  code path changes behaviour for a run that does not set the new switch.

### Locks, threads, stdout interleaving - clean

- No new locks anywhere in the diff; `route_window_on()`'s read-once is a function-local static (thread-safe
  init, C++11), and the batched gate's per-call `getenv` is lock-free. No new threads. The startup line is a
  single complete `fprintf(stderr, ...)` (`generate.cpp:5167-5172, 5174-5183`) in main() before any serving
  thread exists - one write, one line, no interleaving surface.

### Generated files - correct

- `serve/qfn_engine.py`: untouched (and in this tree it is source, not generated - its own header says so; the
  `extract_qfn_engine.py` the brief names does not exist here). Nothing needed regenerating there for this diff.
- `serve/env_switches.py`: the one generated file touched, regenerated via its generator -
  `python3 tools/gen_env_switch_table.py --check` rc 0, and `serve.test_legacy_env_warn` (which fails while the
  file is not what the scan gives) 13 OK.
- The report's note re-verifies: `SAGUARO_ROUTE_WIN` is read in `include/` (`route_window.hpp:35`), outside
  `tools/test_repeatable_switches.py`'s scan (its `SRC` is `engines/qfn/src` only,
  `tools/test_repeatable_switches.py:26`), exactly like `SAGUARO_GRID_PAD` (`engines/qfn/include/strata/kernels/grid_pad.hpp:31`,
  0 hits in the test) - deliberate, and the test passes without it.

### Tests that really exercise the change

- The new CPU code (gate, status predicate, read-once wiring) is pinned by `engines/qfn/tests/core/route_window_test.cpp`
  (registered `engines/qfn/CMakeLists.txt:455-457`): every resolve case per build, the batched predicate, one
  case per startup reason, the 32-combination kActive-agrees-with-gate check, and the fork/exec re-read of the
  env under both builds' defaults. Rebuilt and run here plain and `-DSAGUARO_HIP_GFX906=1`: both rc 0.
- The dual-read is pinned by `tuning_header_arch_family_test` (18 cases, 0 failures, re-run here).
- Item 3's path is pinned end to end (`serve/test_qwen4_frontend.py` `test_medium_end_to_end`, re-run).
- The verify.cpp/generate.cpp integration itself has no CPU test - it is a two-condition branch around a
  pre-existing call plus one print block; `-fsyntax-only` (stub `cuda_runtime.h`, `-std=c++20`) re-run here on
  `generate.cpp`, `verify.cpp`, `layer.cpp`: all rc 0 (this also proves the `#if/#endif` removal at
  `verify.cpp:2429-2441` left the preprocessor balanced). The batched kernels' numerics are `route_window_parity`'s
  (GPU, pre-existing, unchanged - the report's N4 provenance claim re-verifies: present at base `482bf006`,
  `git diff` empty; registered `engines/qfn/CMakeLists.txt:1600-1603` under `SAGUARO_ENABLE_CUDA OR
  SAGUARO_ENABLE_HIP`, guard at :635). The split is honest and disclosed.

### Paths and secrets - clean

- Scanned all 730 added lines of the diff: no `/data`, `/tmp`, `/opt`, `/home`, `/root`, `C:\\` paths, no
  credential-shaped strings. The worktree-only constraint held (this review touched nothing outside it; the
  scratch binaries live under `scratch/`).

## The prior review's findings, re-verified

- **H1 (HIGH, was FIX-FIRST): fixed.** See the correctness section - predicate, geometry, dec_batch, counts,
  device, reason chain, and the drift-proof test all check out; the report's item-1 description was updated to
  the fixed line's (`df657db530`) and matches `generate.cpp:5136-5186` clause for clause. The pruned-Coder arm
  of the card protocol now gets its ACTIVE proof.
- **N1 (Metal wording): fixed.** `engines/qfn/metal/src/engine/stubs.cpp:137` (`bf16_gemv_fp32_mmvf`), `:138`
  (`bf16_gemv_fp32_mmvf_cols`), `:317` (`router_top10`) are stop-the-engine stubs and the only definitions in
  the Metal tree (grep: no other implementation) - so a Metal run that enables the native BF16 projections
  halts before verify's routing, and the batched path is unreachable. See N2 below for one residual wording
  point in the same paragraph.
- **N2 (device 0): fixed.** `cudaGetDevice` at `generate.cpp:5158`; the `cudaSetDevice` for
  `SAGUARO_PRIMARY_DEVICE` runs at `generate.cpp:4617-4630`, earlier in main.
- **N3 (trailing newline): fixed.** `route_window.hpp` ends `0a` (xxd).
- **N4 (parity provenance): fixed.** The report's paragraph now says exactly what the file is (pre-existing,
  unchanged, kernels-not-integration) - re-verified above.
- **FIX-REPORT.md's own claims** (test counts, the H1 effect list (a)-(d), the constraints section) all re-run
  or re-read true. No Co-Authored-By / Claude-Session / Assisted-by trailers on any of the 10 commits.

## Findings (none blocking)

### NIT-1. The tuner recipe's T buckets are the shipped tables', not Qwen4 sweep's own
REPORT-port-route-win.md:128-130 tells the manager to tune Qwen4's (N,K) shapes at T = 4096/8192 ("the two T
buckets the shipped tables use" - verified: the shipped tables' rows carry exactly those two buckets). But the
report's own authoritative list sweeps Qwen4 at T = 512/2048 (prompt) and 1/8 (decode)
(`engines/qfn/include/strata/prefill/gemm_autotune.hpp:297-298`), and those are the T's a `--prefill 512`/
`2048` run actually calls with. A table tuned only at 4096/8192 still loads and serves every Qwen4 call - the
lookup is exact on (type,N,K,ldy) and T nearest-bucket (`hipblaslt_tuning.hpp:116-129`), so T <= 2048 calls
ride the 4096 rows - but the solutions were measured at a T the engine does not call with, and the runtime auto
chunk can reach 8192 anyway (`generate.cpp:899,3561-3562`), which is presumably why the buckets were chosen.
Not wrong, not a code defect - the recipe is manager-facing guidance and the choice is disclosed - but adding
`--shape 2048,...` / `--shape 512,...` (and the decode 8/1 if wanted) to the recipe would cover the sweep's own
list exactly. The manager's card time, their call.

### NIT-2. The report's Metal paragraph: path citation and one causal simplification
REPORT-port-route-win.md:61-64 cites `metal/src/engine/stubs.cpp` - the file is at
`engines/qfn/metal/src/engine/stubs.cpp` (the cited lines 137/138/317 are right). And "the batched path is
unreachable because `--native` does not run on Metal" names only `--native`: `--native-bf16` alone
(`engines/qfn/src/program/generate.cpp:3468`) also sets the projections flag the batched gate requires. The
conclusion is unaffected - any Metal run that enables the native BF16 projections halts at the
`bf16_gemv_fp32_mmvf` stub on the SSM-gate projections long before verify's routing, native-shaped or not -
and the report's stronger claim (were the batched path ever reached, its kernels are stubs too and the engine
halts with "missing ...", no silent per-token fallback) re-verifies. Wording-level only.

### NIT-3. The Python half of the dual-read has no test pinning it
`engines/qfn/strata_control/hipblaslt_tuning.py`'s `header_ok` / `stage_tables` / `check_stage` accept both
magics (`:67-75,105-109,137-141`), but no Python test imports the module (grep: none under tests/, tools/,
serve/) - the C++ loader's dual-read is pinned by `tuning_header_arch_family_test`, the Python mirror is not,
so the two sides could drift unnoticed. Pre-existing shape (header_ok had no test before this diff either),
slightly widened by the dual-read; the change itself is a faithful mirror (verified by reading).

### INFO (no action; recorded so the manager sees them)

- **I1.** The startup line's `n = 2` stand-in (`generate.cpp:5146-5154`): a run whose verify window is always
  one row would print ACTIVE while `moe_route_window` falls back to the per-token calls (bitwise identical,
  just unbatched) - disclosed in the block's own comment and FIX-REPORT.md:52-54. Same for the router-LoRA
  branch (`verify.cpp:2389` `has_gate_l` outranks the window branch at run time; the line cannot know a loaded
  adapter). MTP is the default drafter, so real runs window > 1 row.
- **I2.** verify's window branch (`verify.cpp:2429`) does not check `w_router != nullptr` (branch 2 at `:2408`
  does) - inherited from the pre-port gfx906 branch. A missing router weight fails cleanly, not UB:
  `moe_route_window` errors "is missing" (`layer.cpp:511`) and the per-token fallback's `moe_route` errors the
  same (`layer.cpp:453`). Reachable only with the switch on.
- **I3.** The n == 0 edge: the old layer.cpp gate (`!batched || n == 1`) sent a 0-row window into the batched
  path; `route_window_batched`'s `n > 1` (`route_window.hpp:49-51`) sends it to the empty per-token loop -
  strictly safer, and 0-row windows do not occur (window rows >= 1).
- **I4.** The n == 1 + native-shaped edge with the switch on: branch 3 routes without the TurboRoute and then
  `turbo_drop_apply`s (`verify.cpp:2437-2440`), where the else branch hands `&trt` to `moe_route`
  (`verify.cpp:2449`). The two applications are equivalent by construction - identical keep/bar/renormalise
  expressions (`native_router.cu` `turbo_keep` :67-71 vs `turbo_drop_k` :388-390, same counters :175/:407,
  skip_usage :168-169/:403-404) - and it is the pre-port gfx906 behaviour verbatim. Nothing to do.
- **I5.** The plan's `strata-qwen4-README.md` / `strata-qwen4-0001.patch` are not in the worktree nor anywhere
  in history (`git log --all -- <path>` empty) - disclosed at REPORT-port-route-win.md:18-24. The port was
  verified against upstream `781d7d55a` directly (in this repo's history) instead; see the correctness section.
  If those files ever arrive with more than `781d7d55a` + the plan state, re-read item 1 against them (the
  report's open question, still open).
- **I6.** gfx906 keeps the window router ON by default (pre-port default, upstream-identical); the report's
  open question about flipping it is a one-line change in `route_window.hpp:36-44` and the manager's call.

## GPU tests left to the manager (none run here - this host has no GPU and the run is off-card)

1. `route_window_parity` on CUDA and HIP builds (`ctest -R route_window_parity`) - pre-existing, unchanged,
   but it is the bitwise proof for the batched kernels the window path calls.
2. The plan's one mortar load: Qwen4-35B-A3B greedy, `SAGUARO_HIPBLASLT_TABLE=on` in BOTH arms,
   `SAGUARO_ROUTE_WIN=0` vs `=1`, outputs byte-equal, decode + reads tok/s both arms; on stock Qwen4 the `=1`
   arm must print `route window: SAGUARO_ROUTE_WIN is on but not taken - the native router takes the model's
   shape` (256x8 IS the compiled shape - the line is the startup proof); the ACTIVE arm and the real numbers
   need the pruned-Coder run (a (n_expert, k) the native router does not take) - with H1 fixed that arm now
   prints `route window: ACTIVE - SAGUARO_ROUTE_WIN, <model> (<model's experts>, top-<model's k>), <card>`;
   plus a `SAGUARO_DEC_BATCH=0` run printing the new "not taken - SAGUARO_DEC_BATCH=0" line.
3. The tuner run (item 2's recipe, with NIT-1's T-bucket question in the manager's hands) ->
   `tools/hip/gfx1201-hipblaslt-100100.txt`, then load 2 repeated with the table in place (`TABLE=on` still -
   "auto" never uses a table on gfx1201).
4. `route_window_test` and `tuning_header_arch_family_test` under ctest (run here standalone, rc 0, both builds
   for the former; not via ctest).
5. `hip_prefill_hipblaslt_gemm` (the table load path, `engines/qfn/tests/hip/prefill_hipblaslt_gemm.cpp`).
6. The T4 arm - the router is backend-neutral (shared-C++ gate + router, `bf16_gemv`/`router_top10` built for
   CUDA too, `route_window_parity` registered under CUDA or HIP): `route_window_parity` on the T4 build, and
   the ROUTE_WIN 0/1 byte-equal A/B + startup line if the T4 box runs Qwen4 with `--native`.

## Tests run in this review (off-card, CPU-only, one at a time - every count reproduces the report's)

- `route_window_test` rebuilt from HEAD (`g++ -std=c++17 -Wall -Wextra -I engines/qfn/include`), plain and
  `-DSAGUARO_HIP_GFX906=1`: both rc 0, `route_window_test: ok` (scenarios: unset/on/one-ish/11/off/other and
  the gfx906 four, as built).
- `tuning_header_arch_family_test` rebuilt and run: 18 cases, 0 failures, rc 0.
- `serve.test_qwen4_frontend`: 15 tests OK (the new `test_medium_end_to_end` also run standalone: OK).
- `serve.test_legacy_env_warn`: 13 tests OK. `tools.test_repeatable_switches`: 5 tests OK.
  `tools.test_settings_doc`: 5 tests OK. (Python via the project venv's interpreter.)
- `tools/gen_env_switch_table.py --check`: rc 0 (env_switches.py is the scan's output).
- `-fsyntax-only` (stub `cuda_runtime.h` under `scratch/stub`, `-std=c++20 -DSTRATA_VERSION='"dev"'`) on
  `generate.cpp`, `verify.cpp`, `layer.cpp`: all rc 0, no diagnostics.
- Provenance greps/reads: upstream `781d7d55a` router + `moe_route_window`; base `482bf006` layer.cpp;
  `route_window_parity.cpp` present at base, diff-empty; `b18278ce7e` present; `8c8a5956dc` not an ancestor;
  `rdna_gr` absent from the tree; the shipped tables' magics/versions/T buckets; `tune_hipblaslt.cpp:426` and
  its `--shape T,N,K` + ldy=n; the `tune_hipblaslt` CMake target (`CMakeLists.txt:1039-1041`); the Metal stubs;
  `frontend.py`'s mapping chain; the template's levels; `MODELS.md:455-457`; `DIVERGENCE.md:766`;
  `CHANGELOG.md:328`; `gemm_autotune.hpp:291-311`; `hipblaslt_tuning.hpp`'s gates and `closest`;
  `hipblaslt_tuning.py`'s AUTO_USES_TABLE/AUTO_ARCHS; `grid_pad.hpp:31` + the repeatable-scan scope; commit
  trailers (none on any of the 10).

## Constraints kept

Worktree-only (relative paths; scratch binaries under `scratch/`); no GPU of any kind (no CUDA/HIP test binary,
no engine, no card query); no sub-agents; no questions asked; no code edited (REVIEW-RESULT.md only); no
`git add -A`, no stash; the file is force-added past the shared `info/exclude` that names it - the house way.