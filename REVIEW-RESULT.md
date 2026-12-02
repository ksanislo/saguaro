# Code review - G20 GLM-5.3 elastic state and K/V on AMD

Verdict: MERGE-WITH-NITS

Reviewed `git diff 473e4818c8f8ebabe29f069e2a2c983eb433d7f9..HEAD` against `PLAN-g20-glm-amd-elastic.md`
and `REPORT-g20-glm-amd-elastic.md`. Read-only; only this file written. CPU-only tests run; no GPU, no
engine, no nvidia-smi, nothing outside the worktree (temp/log under `scratch/`). No blockers found - the
port is sound, the NVIDIA path is unchanged by construction, the AMD path mirrors the card-proven
hy4/ik2/QFN shapes, and the gate/OFF/fallback wiring is correct. The nits below are cosmetic or
latent-only.

## What holds up (confirmed, file:line)

- **CUDA behaviour unchanged.** The old inline `Elastic::back` / pool bodies are now the primitives
  `vmm_back`/`vmm_unback`/`vmm_reserve`/`vmm_addr_free` (`src/core/glm_multi.cu:116-146`) holding the same
  `cuMemCreate/Map/SetAccess/Unmap/Release` calls; `from_base`/`why` are `(void)`-unused on CUDA, and CUDA
  `vmm_reserve`/`vmm_back` never set `why`, so the appended `... (why)` in the engine's err strings
  (`glm_multi.cu:713,764,835`) stays empty on NVIDIA - byte-identical messages. Handle storage widened from
  `CUmemGenericAllocationHandle` to `unsigned long long` (`glm_multi.cu:343,369`), a lossless 64-bit
  round-trip; the CUDA give-back (`vmm_unback`, `glm_multi.cu:141-146`) is one span `cuMemUnmap` + release-each,
  exactly the prior `seq_release`/`el_destroy` code.
- **AMD branch matches the proven shapes.** `hip_why` (`glm_multi.cu:158-165`) and the form-learning
  grant (`glm_multi.cu:262-289`) are hy4's (`src/hy4/hy4_model.cu:4500,4547-4574`); `glm_hip_alloc_step`
  (`src/core/glm_memory.hpp:414-418`) equals hy4's `el::hip_alloc_step` (`src/hy4/hy4_elastic.hpp:108-112`);
  the prefix grant size `off+bytes` (`glm_multi.cu:267`) equals hy4's `vram_grant_bytes` (`hy4_elastic.hpp:142`);
  one `hipMemCreate`/`hipMemMap` per granule + one `hipMemSetAccess` per freshly mapped run + one
  `hipMemUnmap` per allocation on give-back (`glm_multi.cu:233-322`) match ik2's `map_units`/batch-6 rule;
  the blocking `hipMemset` zeroing of fresh pages (`glm_multi.cu:309`) is hy4's HIP rule
  (`hy4_model.cu:4598-4599`). The deliberate divergence from hy4 - handles **kept** until give-back rather
  than released at the map - is the QFN pairing the report names, and is consistent throughout.
- **prefix-vs-span grant is safe.** `from_base` is true only where the prefix is genuinely contiguous and
  backed: the fixed part at `off==0`, `grow[0]` abutting it (`r.prefix = gi==0 && r.off==fixed`,
  `glm_multi.cu:726`; `fixed` and every region offset/cap are granule-rounded in
  `el_layout_impl`, `glm_multi.cu:636-676`), and pool layer 0 (`y.off==0`, `glm_multi.cu:379`). Regions
  behind gaps take the span form (`from_base=false`), so a prefix grant never names unmapped VA - the exact
  failure hy4's card check caught (`hy4_elastic.hpp:120-140`).
- **Handle/unmap accounting balances.** On HIP every `vmm_back` pushes one handle per granule
  (`glm_multi.cu:233-242`), `hfixed` holds `fixed/gran`, each grow `h` one-per-granule (grown a granule per
  `seq_grow` step, `glm_multi.cu:828-840`), pool one-per-granule; the give-back walk
  (`vmm_unback`, `glm_multi.cu:323-334`) releases exactly the mapped units, and `el_backed_` is byte-accounted
  at matching granularity (`+e.fixed`/`+e.gran` vs `-=r.backed`/`-=e.fixed`) - no leak, no double release.
- **Gate is consistent and complete.** `GLM_VMM_HERE` is CUDA-or-HIP-with-VMM (`glm_multi.cu:43-45`); the
  matching `&& !defined(SAGUARO_GLM_HIP_VMM)` gates in `load_pack` (`glm_model.cu:3889-3892`) and `glm_plan`
  (`glm_model.cu:1842-1845`) keep pricing/reading aligned. `SAGUARO_GLM_HIP_VMM=1` is a PRIVATE define on
  `maya_engine` (`CMakeLists.txt:626`), which compiles **both** `glm_model.cu` and `glm_multi.cu`
  (`CMakeLists.txt:586`), so the two files cannot disagree. The configure probe body is identical to hy4's
  (`CMakeLists.txt:609-621` vs the hy4 probe at `:913-925`). `<atomic>` is available transitively
  (`src/core/glm_fast_state.hpp:21`), so the HIP-only `std::atomic` use compiles.
- **OFF / no-API fallback is byte-identical.** A HIP build without the API keeps the 1.2.5 stubs and the
  static carve (`glm_multi.cu:686-691,608-619`), and reads `SAGUARO_GLM_ELASTIC` explicit-on only
  (`glm_model.cu:3890`), so an unset env (the new AMD config) still carves whole there. With `=0` everywhere,
  `el_want`/`el_plan` go false and the static path (`glm_model.cu:3919-3948`) is untouched. The setup change
  (`saguaro.py:4253-4257`, `=0` dropped) only changes a ROCm **with** the API; `tools/test_maya_hip.py:313`
  pins it, and no other writer/test still expects `=0` (grep clean).
- **No new lock nesting.** `el_mu_` (`std::mutex`) is held only in `seq_activate`/`seq_grow`/`seq_release`;
  the `vmm_*` primitives take no lock, and `pool_give`/`grow`/`shrink` take none either, so no non-reentrant
  lock is re-acquired. `hipSetDevice(dev)` inside HIP `vmm_back` (`glm_multi.cu:307`) is redundant with the
  caller's already-current part device; no device is left switched where the engine didn't already set it.
- **stdout/stderr interleaving.** Every new line is a single `std::fprintf(stderr,...)` (stdio-locked), and
  the form-learned "say once" uses `std::atomic<bool>::exchange` (`glm_multi.cu:284-289`) - the hy4 pattern.
- **Generated file rule respected.** No `serve/` file changed (`git diff --name-only` shows none), so
  `serve/qfn_engine.py` is correctly untouched and no `extract_qfn_engine.py` run is owed.
- **No out-of-repo path, no secrets.** The only `/data/llm/...` strings are prose - the report's own
  "off-limits" note and text copied inside `ref/REPORT-a2-parity-127.md`. The step-0 re-extraction read the
  a2 report from **in-repo git history** (`git show ea56ad97d:REPORT-a2-parity-127.md`): the added
  `ref/` file is byte-identical to that commit's copy (verified by diff). No credential-like tokens in the
  diff.

## Findings by severity

No correctness bugs. Nit only:

1. (cosmetic) **HIP err strings read "CUDA\<n\>".** The engine's elastic error/why lines prefix
   `glm elastic: CUDA<dev>` on the HIP path too (`glm_multi.cu:713,764,835`, and `hipMemUnmap` line at
   `:326` correctly says HIP). This is the house cuda-wrapper-labeling convention on HIP, so it is not wrong
   per se, but an AMD operator sees "CUDA0" on the load line. Optional to relabel.
2. (minor) **Fixed part is zeroed twice on HIP.** HIP `vmm_back` already memsets each fresh granule it maps
   (`glm_multi.cu:309`), then `el_create` issues a second `cudaMemset(e->base,0,fixed)` over the fixed part
   (`glm_multi.cu:731`). Harmless (one extra device memset at the load); the trailing memset could be skipped
   on the HIP branch.
3. (minor) **Redundant identical retry at `off==0`.** In the `from_base && (g_form==0 || off==0)` branch the
   prefix call `hipMemSetAccess(base, off+bytes)` and its fallback span call `hipMemSetAccess(base+off, bytes)`
   are the same range when `off==0` (`glm_multi.cu:267` vs the span fallback at `:269`), so `rc2` can only
   reproduce `rc1`. hy4 deliberately skips the span retry at `off==0` (`hy4_model.cu:4555`). Wasted call, no
   behavioural effect.
4. (latent) **HIP `vmm_back` assumes `bytes` is a whole number of `gran`.** It maps in `unit=gran` steps
   (`glm_multi.cu:223,233`); every current caller passes a granule multiple (`fixed`, a `grow` offset/cap, or
   exactly one `gran`), but a future non-multiple caller would map a trailing full granule past `bytes` into
   the next region. An assert on `bytes % gran == 0` would make the invariant explicit.
5. (cosmetic) **No-API ROCm stub still says "not on HIP".** `pool_give`'s stub err reads
   `"glm elastic: not on HIP"` (`glm_multi.cu:615`) although the build *is* on HIP, just without VMM; only
   `el_create`'s message was clarified to say so (`glm_multi.cu:690`). Consistent with the broader convention,
   mildly misleading if reached.

## Tests run (CPU only, one at a time)

- `tests/glm_memory_test.cpp` on the `tests.yml:54` line (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra
  -Werror -Iinclude`): **passed** (binary to `scratch/`), including the new `check_hip_alloc_step` row
  (`tests/glm_memory_test.cpp:167-186`) - the arithmetic and the `s >= 2MiB && s % g == 0` loop both hold.
- `tools/test_maya_hip.py`: **64 OK** (the r9700 env row drops the key and pins `assertNotIn`, `:313`).
- `tools/test_settings_doc.py`: **5 OK**.
- `tools/test_docs_new_engines.py`: **7 OK**.
- `tools/check_hip_compat.py`: **green** (the HIP branch uses `hip*` directly and `char*` arithmetic only).
- Full `python -m unittest discover -s tools -p "test_*.py"`: **1652 ran, skipped=84, 1 failure** -
  `test_maya_metal.MetalSetupTests.test_server_environment_for_metal` asserts no `CUDA_VISIBLE_DEVICES` in
  `os.environ`, and this review box exports `CUDA_VISIBLE_DEVICES=''` (plus `HIP_/ROCR_VISIBLE_DEVICES`) to
  keep the cards off. Re-running that module with those three vars cleared (`env -u ...`): **26 OK**. So the
  suite is clean for this change; the lone failure is the review environment's own GPU-disable vars leaking
  into the test's env assertion, not a defect introduced here (the coder's clean-env run was 1652 OK).
- Did **not** run any GPU/CUDA/HIP test binary, the engine, or a server.

## Left to the manager (card work - none ran here; this box has no ROCm/CUDA toolchain)

1. HIP build: configure must print `Saguaro: saguaro-glm grows its state on HIP virtual memory`
   (`CMakeLists.txt:627`) on the RX 9070 XT / ROCm 7.1, and `glm_multi.cu` must compile with
   `SAGUARO_GLM_HIP_VMM=1` (the HIP compile of the port is the main unverified item - source reviewed and
   hip_compat-clean only).
2. Fresh AMD config (no `SAGUARO_GLM_ELASTIC` line): load prints `glm elastic: ... the state reserves ...`
   and the static carve is gone; VRAM at load no longer carves the context whole (compare the kv field /
   `mem_vs_ctx.py` at 32K vs 1M).
3. A long read crossing grows (e.g. 2K->40K at 32K ctx, deeper if affordable): no refused-grow lines, no
   `took the ... grant` line (if it appears the card learned the other form - log it); free VRAM follows the
   conversation and returns on end/park (`seq_release` per-granule unmap).
4. Elastic expert pool on AMD: layer give/take-back lines under pressure; `SAGUARO_GLM_ELASTIC_POOL=0` and
   `SAGUARO_GLM_ELASTIC=0` fallbacks.
5. `SAGUARO_GLM_SEQS>1`: per-conversation `seq_activate` prefix-grant fixed part (the budget words).
6. NVIDIA recompile self-tests on a T4 (behaviour unchanged by construction, but the bodies were reshaped);
   the "20K read at 1M" style row if cheap.
7. The open questions in the report - chiefly GLM's multi-region **span** grant (grow regions behind gaps)
   being the proven ik2/QFN form but new in this combination on the 9070 XT - are card observations for the
   manager; a refusal will name the HIP call + code and fall back via hy4's form retry.
