# REPORT - G12: saguaro-hy4's elastic K/V works on AMD too, and mem_vs_ctx counts a line once (Saguaro 1.2.5-dev)

Plan: `PLAN-g12-hy4-hip-elastic.md`, on top of G3's arenas (`REPORT-g3-hy4-elastic.md`), G4's pooled keys
(`REPORT-g4-hy4-1m.md`) and G11's AMD start (merge `6a0170155`, card: mortar batch 16 - the 9070 XT loads Maya-S
IQ2_S and answers a 20K and a 78K-token read, 445 tok/s read / 17.3 decode, "the elastic-on-HIP gaps are G12").
Mortar card batch 16 (RX 9070 XT, gfx1201, 96 GB RAM) measured what those gaps cost; `ref/placement-lines.txt` and
`ref/c16-hy4-*.out` are its lines. No GPU was touched here and no server was started; nothing in this branch is
measured, only made.

## 1. Why the HIP build was the eager engine - the two #ifdefs, read against the card's own lines

**(a) The VRAM charge moved with the context: `vram_lazy()` said `false` for any HIP build.**
`src/hy4/hy4_model.cu` (the branch's HEAD) read `#ifdef MAYA_USE_HIP → return false`, and `el::charged_rows()`
turns that into "charge `--max-context`, not one elastic step". So `ix_rows_bytes()` / `ix_pool_bytes()` - which
every plan path weighs (`dense_bytes`, `layer_bytes`, `tensor_split`'s `member_bytes`, `do_pick`) - grew with the
ceiling, and the expert placement moved with it: 32768 placed `2501 of 20992 routed experts in VRAM (12%)`,
131072 placed `2132 ... (10%)`, and 131072 ended `382 MiB of VRAM free ... short of the 476 MiB reserve`. The
`1048576` start reserved `3.84 GB` beside the same `0.93 GB` of weights where 32768 reserved `3.68 GB`. The rows
themselves really were one `hipMalloc` per layer (the `#else` stub of `kv_reserve_rows` / `kv_reserve_pool`), so
the *charge* was honest - the elasticity was simply absent, exactly as G3 left it ("elastic VRAM is CUDA-only,
GLM's precedent").

**(b) The host pin was whole-context: `host_elastic()` asked only the promise, and ROCm refuses it.**
The gate read `cudaDevAttrCanUseHostPointerForRegisteredMem` alone - `include/maya/hip_compat/cuda_runtime.h:30`
maps that name to `hipDeviceAttributeCanUseHostPointerForRegisteredMem`, and the driver answers "unsupported",
so the probe failed, no `GranuleArena` was ever opened, and `kv_host_rows()` fell to the one whole-context
`cudaHostAlloc`. The card's log says so in the engine's own shape: at 1048576 the streaming line printed the
**eager** variant `INFO kv_streaming=on kv_resident=32768 kv_host_gb=9.16 (every position in pinned memory)` -
not G3's `kv_host_gb=0.00 ... the rows' pin grows with use` - and the pinned host went 598.7 MiB at 32768 /
578.6 at 131072 / 8643.0 MiB at 1048576 (`ref/c16-hy4-1m.out`: "pinned RAM differs by 8049.2 MiB"). P125w had
already learned this on the *same* card for GLM and QFN: `include/maya/core/granule_arena.hpp:49-56`
(`lazy_wanted(promise, probe)`) and `src/core/glm_model.cu:916-943` (`probe_registered_host_pointer`, whose
comment names mortar's RX 9070 XT). Hy4 just never used the gate.

**(c) The single-card path (checked, nothing found): the elastic machinery is not TP-gated.**
The plan asked whether a "single-card no-TP path" hid a third gap, since mangonel's window-8 PASS was `--tp 4`.
Site by site: `caches()` reserves per (layer, GPU) and runs the same way for one GPU; the grow sits at the top of
`attn_core()` (`(l.res > 0 && kv_host_grow) || kv_grow_rows || (l.ix && kv_grow_pool)`) which every member *and*
the lone card run through; `state_load()` backs the range a saved file lands in before its copies; the spill
fetch pins the slots it fills; the DFly2 drafter names its trunk's reservation through `void* kvv`, which is
backend-agnostic. `host_elastic()` loops `G` (one entry on one card) - the only single-card difference is that
the loop has one iteration, and `hip_vmm_here()` follows the same loop. So the mortar card saw HIP-only `#ifdef`s,
not a TP-only path: the CUDA single-card elastic start was simply never card-tested either (open question 5).

## 2. What changed

### 2a. The host pin opens on the proof, not only the promise - `src/hy4/hy4_model.cu`

* `probe_registered_host_pointer()` (:323, the GLM/QFN probe, hy4's own copy next to `KvPinner`): one backed page
  registered with the arena's own flags (`Mapped | Portable`), and `cudaHostGetDevicePointer` must answer with
  *that page's own address* - which is what every kernel naming `l.hrows` uses. `#if !defined(__linux__)`: false,
  the WDDM answer without the round trip, as GLM's does.
* `host_elastic()` (:4126) now computes both halves and joins them with `maya::core::lazy_wanted(promise, proof)`:
  CUDA keeps the attribute as its answer (unchanged where the driver gives it), HIP gets the arena through the
  proof - `every_device_registers_at_own_address()` (:4149) probes each GPU in `G` with the current device put
  back, because the rows are shared by all of them. Once the arena opens, a start pins 0 MiB again and G3's lazy
  INFO line is the one printed; one extra line says what the probe overruled, once per load (:4641):
  `NOTE the host-pointer attribute is refused here, but a registered page answers with its own address: the rows'
  pin grows with use`. `HY4_KV_HOST_ELASTIC=0`, a refused registration and a refused probe all keep the old
  whole-context `cudaHostAlloc`, line and all.
* **The P125z2 rule, said in code.** `kv_host_give_back()` (:4226) drains every GPU (`cudaSetDevice` +
  `cudaDeviceSynchronize`) before unregistering a granule, when there is a granule to give: a range a queued read
  or write may still name is never given back. HIP runs the give-back for the first time on this branch, and the
  three call sites (the two measurement `restart()`s, the warm-up's reset) only *happen* to be idle - a logits
  readback precedes them. The teardown was already in order (streams synced → `kv_vmm_free()` → arena
  `release()` → `close()`).

### 2b. The rows and the pooled keys reserve on ROCm's own virtual memory - `src/hy4/hy4_model.cu`, `CMakeLists.txt`

* `CMakeLists.txt:852-884` (the `maya-hy4` block): a `check_cxx_source_compiles` for
  `hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` / `hipMemGetAllocationGranularity` /
  `hipDeviceAttributeVirtualMemoryManagementSupported`, defining `SAGUARO_HY4_HIP_VMM` when the ROCm ships them -
  the same shape, from the same snippet as saguaro-ik2's own check (:1056-1094), with the alignment-0 reserve and
  the RECOMMENDED granularity this branch asks for. It prints `Saguaro: saguaro-hy4 grows its K / V on HIP virtual
  memory`, or `this ROCm has no hipMemCreate / hipMemMap - saguaro-hy4 keeps its K / V one allocation`.
* `vmm_granule()` gained a HIP definition (:406): the attribute, then ik2's granule guard (its `granule_rounding`,
  `src/ik2/ik2_vmm.hpp:358-380`): the MINIMUM granule is the support test and the fallback, the RECOMMENDED one is
  used only when it is a power of two and at least the minimum; 0 = cannot. (The review's nit 5: a recommended
  under the minimum would answer "can", reserve, and then refuse every grow's `hipMemCreate` per request instead
  of starting eager.)
* `vram_lazy()` (:2036) is the env switch and, on HIP, `hip_vmm_here()` (:2049) - the macro present *and* every
  GPU in `G` saying it manages virtual memory, decided once the devices are open. With it the plan charges one
  elastic step at 32768, 131072 and 1048576 alike, which is the promise the window-8 check reads.
* The HIP branch of the VMM members (:4408-4585) is the *sibling engines' proven shape*, not a translation of the
  CUDA one: the reservation at **alignment 0** (a recommended-aligned reservation on this ROCm lands its offset-0
  step and nothing past it - `src/ik2/ik2_vmm.hpp`'s card row, whose own fallback is alignment 0, which QFN's
  `vmm.cpp` always used); **one allocation per grow, mapped whole at its own offset**, the handle released at the
  map (one mapping IS one allocation on ROCm: `hipMemUnmap` across two is refused whole, so the teardown unmaps
  exactly what one create mapped, span by span, printing a line if the driver refuses one); one access grant for
  the freshly mapped span; and each grow **zeroes the span it mapped** on that reservation's own GPU before
  anything names it. The last point is worth the sentence: nothing documents a fresh page as zero on either
  backend, the eager path's pooled keys got their zeros from `caches()`' whole-context `cudaMemset` - which
  `l.poolv == nullptr` skips precisely for the elastic path - and the rows were `cudaMalloc`'d uninitialized and
  read zero only because the tags never name an unwritten one. Zeroing a fresh span keeps both answers.
* Every call was read against `src/ik2/ik2_vmm.hpp`'s HIP branch line by line (same calls, same argument shapes,
  same enum names) and against the configure snippet, whose symbol set is a superset: the first compile of this
  branch is a HIP build, and it happens only where the snippet compiled first.

### 2c. Where ROCm cannot do it: said once, in the log and in the docs

A HIP build without the API (macro off), or a GPU refusing the attribute / the granule, keeps the plain
whole-context allocation - and the plan then charges the whole context, which is honest for that allocation. The
engine says which refusal it met, once per load (:4242, `kv_vram_off_once`), from the site that falls back:
`NOTE elastic KV rows off: this ROCm has no hipMemCreate / hipMemMap - a context's rows are allocated whole at
the load, as before (HY4_KV_VRAM_ELASTIC=0 says the same on a GPU that can do it)`, or
`NOTE elastic KV rows off: HIP0: no virtual memory management - ...` / `... the address range of N MiB was not
reserved`. `docs/HY4-FLASH.md` gained a Limits bullet with the two lines, the probe gate and the "charges the
context there, so the experts move with the ceiling there" consequence; `docs/DIVERGENCE.md` HY4 item 7 names both
APIs and the gate, item 8 is now "on AMD since G11, run since batch 16, recommendation on one flag".

### 2d. `tools/mem_vs_ctx.py`: the server's echo was counted twice

The card run read `experts in VRAM 5002` for a log saying `2501 of 20992 routed experts in VRAM` (and 8446 / 4182
in the other table). The engine's INFO lines sit in the log twice - as the engine wrote them to its stderr, and again as the server's own echo of them: `tee_server_log`
appends the server's lines to the very file the engine's stderr goes to, and `StampedStdout`
(`serve/server.py:10466-10486`) puts `logctx`'s clock in front of every line starting `[saguaro]`. So the file holds
`INFO CPU lane: 2501 of 20992 ...` and `2026-11-29 23:35:19.154 [saguaro] INFO CPU lane: 2501 of 20992 ...`, and
`EXPERT_VRAM_RES` / `EXPERT_POOL_RES` sum every match of the text.
`dedupe_engine_lines()` (new, before `parse_placement`) drops a stamped echo whose message the log also holds as
written, and keeps a message that exists *only* stamped once, stamp off, dropping its further copies; the lines
the engine wrote are never touched, so DS4's one placement line a card is still summed over the cards.
`parse_placement` reads over it; the budget-line print is left as it was (a duplicate display line is noise, not
a figure).

### 2e. setup: the recommendation is one flag - `saguaro.py`

`family_fit()`'s four-equal-cards clause said `backend != "hip"` with the comment "never recommended until it has
run on a card". It has run (batch 16), so the open question is now the memory, and that is one flip:
`HY4_AMD_RECOMMENDED = False` (:8923, named in the docstring and the clause's comment), the clause reading
`(backend != "hip" or HY4_AMD_RECOMMENDED)` (:8950). Off, it reads exactly as before.

## 3. Why the answers are the same, and the OFF paths

No kernel, layout, rounding or launch order moved; `hy4_elastic.hpp`'s arithmetic is untouched (one comment). The
CUDA branch of the VMM members is byte-identical - the new code is a `#elif` between it and the stub - and
`vram_lazy()` / `host_elastic()` answer for CUDA exactly as they did wherever the driver gives the promise.
`HY4_KV_HOST_ELASTIC=0` / `HY4_KV_VRAM_ELASTIC=0` still reproduce the pre-G3 start on both backends; a HIP build
whose configure check failed compiles the same stub it compiled before (plus the once-line). Registration and
mapping stay strictly ahead of the launches that name the bytes (the grow is the first thing `attn_core()` does,
`state_load` backs before its copies, the spill fetch pins its slots before its reads), and unregistration now
follows a device drain instead of an assumption.

## 4. Build, HIP check

* `cmake -S . -B scratch/build-g12-hy4 -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON` - configured;
  `ninja -C scratch/build-g12-hy4 maya-hy4 hy4_elastic_test` - **built**, `saguaro-hy4` linked, the standing
  warnings only (`mm3_os.hpp` volatile compound assignment, `hy4_model.cu:8500` lambda return, `hy4_model.cu`
  unused `ffe`, `hy4_vision.cu` unused `pr`, `hy4_kernels.cu` unused constants). Re-run after the last two engine
  fixes: `[2/2] Linking CXX executable saguaro-hy4`, no new warnings.
* `tools/check_hip_compat.py` - **clean** ("every CUDA name and header the HIP build compiles has a mapping"):
  the HIP-only code calls `hip*` names inside `MAYA_USE_HIP` blocks, and the shared helpers it adds
  (`cudaMemset`, `cudaSetDevice`, `cudaGetDevice`, `cudaDeviceSynchronize`, `cudaHostRegister`,
  `cudaHostGetDevicePointer`, `cudaHostUnregister`) are all in the shim.
* `tools/hip_syntax_check.py src/hy4/hy4_model.cu` - **could not be run here**: this worktree's fence has no
  ROCm (`FileNotFoundError: /opt/rocm/llvm/bin/clang++ not found`, `SAGUARO_HIP_SYNTAX_ROCM` unset), the same state the G11 review recorded
  ("the HIP syntax check could not be re-run here"). The HIP branch therefore has the coverage the ik2 round had and no more:
  a configure-time snippet that must compile before the macro is set, a call-for-call read against
  `src/ik2/ik2_vmm.hpp` (which runs on an AMD card), and `check_hip_compat`. Its first real compile is the card
  build - which is why the branch touches **no** hip* symbol that ik2's HIP branch or the snippet does not already
  use. That read caught two slips a CUDA build cannot see, fixed in `5f8751ee4`: `hipDeviceptr_t` is an integer
  type (`p != nullptr` would not compile), and `cudaMemset` runs on the *current* device, so the grow takes
  `rec->dev` first.

## 5. Tests run, one module at a time

* `./scratch/build-g12-hy4/hy4_elastic_test` - **ok** (the pin steps, the store/fetch spans, the doubling
  regions - the header G12's HIP branch reuses unchanged).
* `python -m unittest tools.test_mem_vs_ctx` - **Ran 44 tests ... OK** (43 before; the new one is
  `test_the_servers_stamped_echo_counts_a_line_once`: batch 16's log with both copies reads 2501, DS4's two
  identical card lines with their echoes still read 6144, an echo-only log reads 2501 once).
* `python -m unittest tools.test_setup_hy4` - **Ran 35 tests ... OK**.
* `family_fit` re-called inline (not a module): four RX 9070 XT cards → `glm` with the flag off and `hy4` with it
  on; four T4s → `hy4` - so `tools/test_setup_amd.py`'s AMD pins keep their meaning without that module running.
* Nothing else was run; no GPU, no server, no `/health`.

## 6. What the card test must check (the manager's rerun of batch 16)

1. `tools/mem_vs_ctx.py <the HIP config> --contexts 32768,131072` and `--contexts 131072,1048576`. Expected:
   `experts in VRAM` equal between the two contexts (and printed once, not doubled), the GPU row within
   max(2%, 256 MiB), the pinned rows equal at whatever the warm-up left (its give-back is what drains), and - with
   streaming on at both - the streaming line as `kv_host_gb=0.00 ... the rows' pin grows with use: 0 MiB of pinned
   RAM at start, up to X GB`. A `NOTE elastic KV rows off: ...` or the absence of G3's lazy line names which way
   this ROCm went; a FAIL on `pinned RAM declared` alone is the tool comparing the *ceiling* (G3 open question 5),
   not held memory.
2. The configure message: `saguaro-hy4 grows its K / V on HIP virtual memory` (else the rows really are whole and
   item 1's `experts in VRAM` moves with the context, with the NOTE line saying so).
3. `NOTE the host-pointer attribute is refused here, but a registered page answers with its own address: the rows'
   pin grows with use` appears exactly once on a ROCm build where the arena opened by the probe.
4. The answers: the same greedy prompts as batch 16 (the 20K and the 78K read) before and after, and with
   `HY4_KV_HOST_ELASTIC=0 HY4_KV_VRAM_ELASTIC=0` - identical tokens.
5. A conversation crossing the 32768 step on a HIP start (the pin steps, then the doubling regions, then the pools
   as groups complete), one crossing 131072 with `--max-context 1048576`, a rewind inside pinned rows, and a
   refused grow (`HY4_KV_VRAM_ELASTIC` on a nearly full card): the request ends with `elastic KV rows: ... cannot
   back ...` and the engine lives.
6. The give-back and the teardown: `QUIT` / idle-unload after a long conversation returns both the pinned RAM and
   the VRAM (the HIP teardown unmaps span by span; a refusal prints
   `saguaro hy4: HIP<n> unmap refused at <N> MiB of a cache ...`).
7. One-GPU CUDA (the path no card has run either): the same start on one T4 with `--max-context` 32768 vs 131072 -
   `experts in VRAM` equal, the lazy INFO line, a read past the step.

## 7. Open questions

1. **Does gfx1201's ROCm *runtime* actually grant VMM at run time?** The configure check proves the headers and
   the link; the GPU answers `hipDeviceAttributeVirtualMemoryManagementSupported` only at the load. If it refuses,
   the branch behaves exactly as batch 16 did and says so once - a card answer either way, and the plan's "where
   ROCm cannot do it, say so" case.
2. **The probe's `dp == host` requirement on ROCm.** It is what GLM and QFN use and what mortar answered once;
   a host with the IOMMU off / HMM unavailable, or a driver returning a distinct device address, falls back to the
   whole-context pin - correct, but it would read as "the 1M start pins 9 GB again". The NOTE line distinguishes
   it (no NOTE line at all = the eager path by refusal).
3. **`HY4_KV_VRAM_ELASTIC=0` and a partial refusal on a multi-GPU HIP start**: `hip_vmm_here()` is all-or-nothing
   over `G` (so the charge and the allocation agree), while `kv_reserve_rows` still falls back per GPU; a mixed
   rig (one VMM GPU, one without) charges the step and allocates one card's rows whole - under-charged by that
   card's rows. Same shape as CUDA's today, and no such rig is known; a note if one appears.
4. **The docs still saying "not yet run on an AMD GPU"** - `docs/MODELS.md`'s Hy4 row, `docs/AMD_SAGUARO.md`'s
   table, `serve/models.py`'s fit line (pinned by `serve/test_new_engines_ui.py:352`, a module this plan does not
   name, so it went unread and unrun). `docs/DIVERGENCE.md` item 8 records that the manager's card result replaces
   them; the recommendation flip is `HY4_AMD_RECOMMENDED`.
5. **No card has ever run the elastic start on ONE CUDA card** (mangonel ran `--tp 4`; G3/G4's card tests too).
   Read site by site here (1c) and unchanged by this branch, but unread by any machine.
6. **CHANGELOG**: the 1.2.5 draft section carries one user-facing line per merge; G12's line (Hy4-Flash on AMD:
   the memory stops moving with the context) is dev's to place, as with G3/G4.
7. Version: the plan's "1.2.5 if small, else 1.2.6" - `VERSION` is still `1.2.5-dev` and 1.2.5 unreleased, so
   nothing was bumped; the manager's release commit decides, and this is a memory-behavior change on one backend.

## 8. Files and commits

| file | what |
| --- | --- |
| `src/hy4/hy4_model.cu` | the probe + `lazy_wanted` gate, the give-back's drain, `vmm_granule` / `vram_lazy` / `hip_vmm_here` for HIP, the `SAGUARO_HY4_HIP_VMM` branch of `KvVmm` / `kv_vmm_back` / `kv_reserve_rows` / `kv_reserve_pool` / `kv_grow_*` / `kv_vmm_free`, `kv_vram_off_once`, the two new INFO/NOTE lines |
| `src/hy4/hy4_elastic.hpp` | one comment (`elastic false` also means "a ROCm or GPU without the API") |
| `CMakeLists.txt` | `HY4_HIP_HAS_VMM` / `SAGUARO_HY4_HIP_VMM` for `maya-hy4`, the two configure messages |
| `tools/mem_vs_ctx.py` | `SERVER_ECHO`, `dedupe_engine_lines()`, `parse_placement` over it |
| `tools/test_mem_vs_ctx.py` | the batch-16 log, DS4's two cards with echoes, an echo-only log |
| `saguaro.py` | `HY4_AMD_RECOMMENDED` and the `family_fit` clause / docstring |
| `docs/HY4-FLASH.md` | the Elastic-K/V-on-AMD bullet (both refusals' log lines), the AMD bullet's card result |
| `docs/DIVERGENCE.md` | HY4 items 7 and 8 |

Commits on `saguaro/q1-g12-hy4-hip-elastic` (base `fba6d7e02`), one per step, only the files each touched:

1. `f2cc3b7ee` - the engine: both halves elastic on HIP (host gate + give-back + the ROCm VMM branch)
2. `5e6ff19d4` - `tools/mem_vs_ctx.py` + its test: a line counted once
3. `2beecc5ba` - `saguaro.py` + `docs/HY4-FLASH.md` + `docs/DIVERGENCE.md`: the one flag and the AMD docs
4. `5f8751ee4` - the HIP branch's two compile slips (`p != 0`, the memset's device) and its comment
5. `21f2724df` - the `SERVER_ECHO` comment naming the two server pieces (module re-run: 44 OK)
6. this report (force-added past the checkout's `REPORT-*.md` exclude, as the sibling reports)
