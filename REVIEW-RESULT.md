**MERGE-WITH-NITS**

# REVIEW-RESULT - G12 (hy4 elastic K/V on HIP + mem_vs_ctx double count), diff fba6d7e02..591856c11

Re-review of `git diff fba6d7e028debffcd2ca6526b7bd35bf6b7e43fb..HEAD` (HEAD `591856c11`) against
`PLAN-g12-hy4-hip-elastic.md` and `REPORT-g12-hy4-hip-elastic.md`, this round carrying the previous review
(`b79b29dde`, MERGE-WITH-NITS), the card's batch-18 FIX-FIRST (`60e24b571`) and the fix round (`FIX-REPORT.md`)
into the diff. All five old nits are fixed in code and re-verified here (NOTE gated on `lazy` `src/hy4/hy4_model.cu:4660`;
`hip_vmm` whole-published `std::atomic<int>` `:2057-2071`; the give-back restores the caller's device `:4241-4248`; the
`_WIN32` probe guard `:324`, GLM's spelling at `src/core/glm_model.cu:924`; the ik2 minimum guard at `:409-430`, checked
against `src/ik2/ik2_vmm.hpp:358-380`); the card's build failure is fixed at its five sites and the card rerun PASSes
(`CARD-RESULT-batch18b.md`). No correctness bug found this round; the findings are a code comment that overclaims and
drifted report line numbers. No code was edited.

## Findings by severity

1. **NIT - `kv_vram_off_once`'s comment claims a charge that one call path did not make.**
   `src/hy4/hy4_model.cu:4253-4255`: "The plan already charged the context (`vram_lazy` false), so the start is the
   pre-G3 start." True for three of the five call sites - `:4517`, `:4551` (granule 0 ⇒ `hip_vmm_here` false ⇒
   `charged_rows` charges `max_ctx`) and the stubs `:4609`/`:4613` (macro off ⇒ `vram_lazy` false, and `:4490` charges
   `min(rows, kv_charge_cells())` = the whole rows anyway). False for the two "... range of N MiB was not reserved"
   sites (`:4514`, `:4548`): reaching `hipMemAddressReserve` means `vmm_granule != 0`, so `hip_vmm_here` was true, the
   plan charged one elastic step, and `gp.alloc` then takes the whole context - the start spends more than the plan
   charged, exactly CUDA's pre-existing reserve-failure fallback (`:4329`, `:4365`), which disagrees the same way
   without saying anything. The NOTE's own text stays true, and the failure needs a driver whose granule probe passes
   yet refuses an allocation-granularity-rounded VA - rare, and mixed-rig open question 3 already frames the family.
   Worth a sentence in the comment ("except where the reserve itself failed - then the plan under-charged, as CUDA's
   fallback at `:4329` does").

2. **NIT - the report's engine line numbers drifted when the nit fixes added lines.**
   `REPORT-g12-hy4-hip-elastic.md` cites `host_elastic` `:4126` (now `:4136`), `every_device_registers_at_own_address`
   `:4149` (`:4159`), `kv_host_give_back` `:4226` (`:4236`), the probe NOTE `:4641` (`:4658-4662`), `kv_vram_off_once`
   `:4242` (`:4256`), the HIP VMM branch `:4408-4585` (`:4419-4604`), `vmm_granule` `:406` (`:409`), `vram_lazy` `:2036`
   (`:2044`), `hip_vmm_here` `:2049` (`:2057`); `saguaro.py:8923`/`:8950` and `serve/server.py:10466-10486` are exact.
   `02d26d66f` moved only section 2b's `vmm_granule` line; section 8's commit table likewise stops at the first six
   commits (the fix round lives in `FIX-REPORT.md`). Prose-only, but the report is what the next card reader follows.

3. **INFO - the flag's ON side has no test-module pin.** `HY4_AMD_RECOMMENDED = True` (four equal AMD cards → `hy4`)
   is verified only by the report's inline re-call (section 5); `tools/test_setup_amd.py:94` pins the OFF reading
   (`glm`) - correctly, since the flag is `False` at `saguaro.py:8923` and the clause at `:8950` reduces to the base
   reading - and that module is outside this plan's run-set anyway. When the manager flips the flag on this card
   result, a pin should ride with it.

4. **INFO - "equal" in report section 6 item 1 is the tool's 2% rule in practice.**
   `CARD-RESULT-batch18b.md:2` reads 2501 vs 2460 experts between 32K and 131K: `tools/mem_vs_ctx.py:27-28`,
   `:609-610` pass placement figures that differ by at most 2%, and 41/2501 = 1.6% - so the PASS is the tool's verdict,
   not bit-equality; a residual 1.6% of placement still weighs the ceiling somewhere the charge does not flatten.
   Know it before reading the next card row as "the two starts differ".

5. **INFOs that stand from the last round (each recorded, no action owed):** alignment-0 reservation is ik2's/QFN's
   proven shape (`:4496`, `:4531` vs `src/ik2/ik2_vmm.hpp:488`, `engines/qfn/src/core/vmm.cpp:358`); the grow's
   blocking `cudaMemset` is the deliberate ordering - the comment the review asked for is in at `:4471-4476`;
   the probe gate is intentionally CUDA-visible where the driver refuses the promise (`:4151`, P125w's, as
   `src/core/glm_model.cu:1001-1003`); the mixed-rig all-or-nothing charge vs per-GPU fallback is open question 3 and
   predates the branch on CUDA. One addition: `-Wpointer-arith -Werror=pointer-arith` ride after `-w`
   (`tools/hip_syntax_check.py:67`) and the fence showed a plain gcc swallows them there - so off the card the
   `void_arith` scan (`tools/check_hip_compat.py:125`, `:236-246`, `:266`) is the check that carries the promise, as
   `FIX-REPORT.md` states; on the card clang makes the arithmetic a hard error anyway (batch 18's log).

## The brief's checklist, verified

- **Correctness.** Every HIP driver-failure path cleans up its own step: `hipMemMap` refusal releases the handle
  (`:4455-4460`), the access refusal unmaps the fresh span (`:4465-4468`), the memset refusal unmaps (`:4478-4481`),
  `spans` records only successes (`:4484`), and teardown unmaps exactly one create per `hipMemUnmap` span-by-span
  (`:4595-4601`) - ik2's shape, where a multi-allocation unmap is refused whole. Grow ordering holds: the grow is the
  first thing `attn_core` does (`:6313-6314`), `state_load` syncs every GPU (`:12339-12344`) and backs rows and pools
  (`:12348-12353`) before any copy (`:12355+`), and the span is zeroed by a blocking memset taken on the
  reservation's own device (`:4477-4478`) before anything names it. The five addresses walk as `(char*) base + off`
  cast to `hipDeviceptr_t` after the sum (`:4455`, `:4465`, `:4467`, `:4480`, `:4596`) - no void* arithmetic remains
  on a HIP-compiled line (re-verified below). The probe (`:323-342`) registers one backed page with the pinner's own
  flags and demands `dp == host`, restoring the error state and unmapping on every path.
- **OFF paths unchanged where promised.** CUDA `vram_lazy` is the base's predicate in two statements
  (`:2044-2051`); `HY4_KV_VRAM_ELASTIC=0` returns before `hip_vmm_here` (`:2045-2046`) and before the granule/reserve
  paths (`:4490-4491`, `:4525-4526`); `HY4_KV_HOST_ELASTIC=0` never probes (`:4139-4140`, probe only on
  `want && !promised` `:4151`); the give-back's `any` check returns before any device call (`:4237-4240`), so the
  eager/arena-less start is byte-for-byte the old one. The CUDA `#if !defined(MAYA_USE_HIP)` VMM members are untouched
  - the diff's only mark there is the `#elif` at `:4419`. `hy4_elastic.hpp` is one comment. The one intended
  OFF-adjacent change is the plan's ask: the once-said refusal NOTEs (`:4256-4261`, stub `:4609`/`:4613`) - an
  explicit `=0` still short-circuits, and on a macro-off build it also says the true "no hipMemCreate / hipMemMap".
- **P125z2.** `kv_host_give_back` drains every GPU (`cudaSetDevice` + `cudaDeviceSynchronize`, `:4244-4247`) only
  when a granule exists, before `release` (`:4249-4250`), and restores the caller's device (`:4248`); registration
  and mapping stay strictly ahead of the launches that name the bytes.
- **Locks / threads / stdout.** `KvVmm::mu` is taken only at `:4562`; `kv_vmm_back` takes no lock, so no nesting;
  rows, pools and host arena grow sequentially; `hip_vmm` is read and written only through `hip_vmm_here` on the
  atomic, published whole from a local (`:2060-2069`). New lines ride `info.push_back` (`:4259`, `:4661`) - the
  engine's batched style, no new interleaver; the only direct writer is the one-line teardown `fprintf(stderr, ...)`
  (`:4597-4598`), matching ik2's. No new thread.
- **Generated file rule.** `git diff fba6d7e02..HEAD -- serve/qfn_engine.py engines/` is empty; nothing bypassed
  `tools/saguaro/extract_qfn_engine.py`.
- **Tests exercise the change.** `tools/test_mem_vs_ctx.py:340-363` pins all three counting claims (the batch-16
  double copy reads 2501, DS4's two card lines with their echoes still sum 6144, an echo-only log counts once), and
  `SERVER_ECHO` (`tools/mem_vs_ctx.py:338`) matches the real stamped format produced by `StampedStdout`
  (`serve/server.py:10466-10486`) through `tee_server_log` (`:10489`); `parse_placement` reads over the dedup
  (`tools/mem_vs_ctx.py:371`) while untouched parsers keep the raw text. `hy4_elastic_test` guards the shared header
  the HIP branch reuses unchanged. The HIP branch's fence-side coverage is the configure-gated snippet
  (`CMakeLists.txt:849-887`, ik2's shape at `:1105-1131`) plus the scan; its real compile and run is the card - which
  now PASSes both memory pairs.
- **No paths outside the repo, no secrets.** The new code opens no files (the probe is an anonymous `mmap`; the VMM
  calls are driver-only); the only absolute paths in the diff are the quoted compiler log inside
  `CARD-RESULT-batch18.md`. `VERSION` stays `1.2.5-dev` with 1.2.5 unreleased, as open question 7 records.

## Re-ran in this review (one module at a time)

Working tree clean at `591856c11`; `ninja -C scratch/build-g12-hy4 maya-hy4 hy4_elastic_test -n` -> "no work to do"
(the committed HEAD is what was built). `./scratch/build-g12-hy4/hy4_elastic_test` -> **ok**.
`python -m unittest tools.test_mem_vs_ctx` -> **Ran 44, OK**. `python -m unittest tools.test_setup_hy4` ->
**Ran 35, OK**. Beyond the plan's set, read-only: the `void_arith` function of `tools/check_hip_compat.py` run
in-process says **clean at HEAD**, and against `60e24b571`'s `hy4_model.cu` it names **exactly** the card's five
lines (4441, 4451, 4453, 4462, 4578) - both FIX-REPORT claims independently reproduced. `tools/hip_syntax_check.py`
remains un-runnable in this fence (no ROCm clang, the state both prior rounds recorded); clang on the mortar card is
its real execution, and batch 18b passed it.

## Bottom line

The plan's two #ifdefs are fixed in the sibling engines' card-proven shape, the double count is deduped with the
two-card sum preserved, the AMD recommendation is one honest flag, the refusal paths say what they are once, and the
mortar rerun that the last round called for the next evidence has arrived PASS - 2501 vs 2460 experts and a 75.9 MiB
GPU diff between 32K and 131K, and the 1M start's 9.16 GB host pin gone. Nothing blocks: finding 1 is a two-line
comment and finding 2 a line-number refresh in the report, each a follow-up touch.
