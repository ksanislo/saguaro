# REPORT-g1-fatal-trace-all — the fatal-signal stack print on every engine (Saguaro 1.2.5)

Branch `saguaro/q1-g1-fatal-trace-all`, on top of `a065bb515` (dev, 1.2.5-dev). Plan:
`PLAN-g1-fatal-trace-all.md`; audit row/gaps: `ref/REPORT-a1-engine-parity.md` (the
"fatal-signal stack print" column: QFN **yes**, GLM/DS4/MM3/HY4/IK2 **no**). No server
started, no GPU touched, no model pack used.

## 1. What changed

QFN's `saguaro_fatal_trace` (`engines/qfn/src/program/generate.cpp:2830-2840`, commit
`3b94f71dc`) prints `backtrace()` to stderr (the engine log) on SIGSEGV/SIGBUS/SIGABRT/
SIGFPE/SIGILL and then re-raises for the default action. It is now shared and installed on
the five engines that lacked it. The header fits (every engine already has `include/` on its
include path and includes `maya/...` headers), so it is a shared header, not a copy; QFN
keeps its own inline copy (different tree, `engines/qfn`).

- **`include/maya/platform/fatal_trace.hpp`** (new): QFN's handler verbatim as
  `maya::platform::saguaro_fatal_trace(int)` + `maya::platform::install_fatal_trace()`
  (the same five signals, the same log line `saguaro: FATAL signal %d - stack (%d frames),
  saguaro_fatal_trace at %p:`, the same `write(2,…)` + `backtrace_symbols_fd(…,2)` +
  `signal(SIG_DFL)` + `raise`). Linux-only (`#if defined(__linux__)`), as QFN's is; off
  Linux `install_fatal_trace()` is a no-op. Header-only `inline` (no CMake change, no new
  source file in any target). Added `#include <initializer_list>` (g++ needs it for the
  brace-init list; QFN's TU already pulled it in).
- **GLM** `src/program/generate.cpp`: include + `maya::platform::install_fatal_trace();` as
  the first statement of `main` (`:5426`), before the env report, the CUDA-module setting
  and the model load.
- **DeepSeek** `src/ds4/ds4_main.cpp`: same, first statement of `main` (`:4462`).
- **MiniMax** `src/mm3/mm3_main.cpp`: same, first statement of `main` (`:2004`).
- **Hy4** `src/hy4/hy4_main.cpp`: same, first statement of `main` (`:1883`).
- **Inkling** `src/ik2/ik2_main.cu`: same, first statement of `main` (`:7404`).

Installed at start, before the model loads, on every engine. The install is additive: it
registers handlers for five signals none of these engines already handle (GLM/DS4 only
`SIG_IGN` TERM/INT/PIPE, MM3/HY4 only SIGPIPE, IK2 only SIGUSR1) — no existing handler is
overwritten, results are unchanged (exact). `engines/qfn`, `serve/server.py` and
`serve/qfn_engine.py` are untouched, so the extractor owed nothing.

Commits (one per engine, header with GLM): `3b1eea285` glm+header, `f2bed8f91` ds4,
`3c6bd2002` mm3, `c8ba315f6` hy4, `d5289f86a` ik2.

## 2. Files

`include/maya/platform/fatal_trace.hpp` (new, 46 lines); `src/program/generate.cpp`,
`src/ds4/ds4_main.cpp`, `src/mm3/mm3_main.cpp`, `src/hy4/hy4_main.cpp`,
`src/ik2/ik2_main.cu` (3 lines each: one include + two at the top of `main`).

## 3. Build (CUDA sm_75) + HIP check

One new dir under `scratch/`: `scratch/build-g1`, configured
`-G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
-DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`.
All five engine targets built clean: `saguaro-glm`, `saguaro-ds4`, `saguaro-mm3`,
`saguaro-hy4`, `saguaro-ik2` (186/186 steps; the only warnings are pre-existing ones in
untouched code — `generate.cpp:1562/1637/1694` missing-field-initializers,
`ik2_main.cu:199/1545` and `ik2_kernels.cu`/`mm3_exl3.cu` unused — none from a touched file
or from the header). `nm -C` shows `maya::platform::saguaro_fatal_trace(int)` in each binary
(`install_fatal_trace` inlines into `main`); each engine starts and parses args past the
install without crashing (`--version` / usage printed; no GPU touched).

HIP: `tools/hip_syntax_check.py` cannot run on this host — no ROCm install
(`FileNotFoundError: …/llvm/bin/clang++`), the same gap earlier reports record; the
gfx1201 device-pass of `src/ik2/ik2_main.cu` is owed on a ROCm box. What was checked here:
`tools/check_hip_compat.py` clean ("every CUDA name and header the HIP build compiles has a
mapping, and no inline PTX" — the change adds no CUDA/HIP name); the header is pure POSIX
host code and `g++ -std=c++20 -fsyntax-only -DMAYA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1` of a
TU that includes it and calls `install_fatal_trace()` is clean (rc 0).

## 4. Tests run (one at a time) and results

Engine unit tests — the CPU-only ones from the sm_75 build (`ctest -R '^name$'`, plus the
host-only binaries not registered with ctest run directly), no GPU:

- GLM / shared: `glm_memory_test`, `granule_arena_test`, `idle_gate_test`, `env_report_test`,
  `env_switch_test`, `conv_cache_test`, `controller_test`, `draft_policy_test`,
  `draft_cost_test`, `prefill_failure_test`, `file_expert_source_test`,
  `expert_cache_lend_test`, `gguf_reader_test`, `vram_late_test`,
  `exl3_hip_scalar_policy_test` — all PASS.
- DS4: `ds4_path_policy_test`, `ds4_draft_placement_test`, `ds4_prefill_stats_test`,
  `ds4_pcie_test`, `ds4_ram_slice_test`, `ds4_watchdog_test`, `ds4_marks_test`,
  `ds4_logprobs_test`, `ds4_ablate_test`, `ds4_cpu_prepare_rows_test`,
  `ds4_cpu_prepare_stub_test`, `ds4_prompt_mem_test`, `ds4_multi_attn_plan_test`,
  `ds4_packinfo_test`, `ds4_store_test`, `ds4_markov_q8_test`, `ds4_iq_host_test`,
  `ds4_engram_reader_test`, and the rows tests under their ctest names
  `ds4_iq512_rows` / `_default`, `ds4_iq_avx1_rows` / `_default`,
  `ds4_iq1_rows_nopdep` / `_measured` — all PASS.
- MM3: `mm3_sampler_test`, `mm3_lane_plan_test`, `mm3_slots_test` — PASS.
  `mm3_lane_test` — **SIGILL (rc 132)**: this host is an AVX1-only Xeon E5-2660 v2 and the
  test links `exl3_cpu.cpp`'s AVX2/FMA rows; pre-existing environment limit, unrelated to
  this change (the test does not link `mm3_main.cpp` or the header).
- HY4: `hy4_plan_test`, `hy4_populate_test`, `hy4_ring_test` — all PASS.
- IK2: `ik2_cpu_test` — PASS ("all passed").
- Not run: `strata_fmt_test` (needs a `.strata` pack argument, not a self-test),
  `ds4_cpu_flow_test` (a long CPU-lane timing loop, not ctest-registered; timed out at
  240 s with no output).

Server (mock/scripted engines, no GPU, no server started):
`python -m unittest serve.test_server` → **186 tests OK**;
`python -m unittest serve.test_priority` → **80 tests OK**.

## 5. What a card test must check

On a real card, with an engine loaded (and again mid-request), send it a fatal signal —
`kill -SEGV <pid>` (and once `-ABRT`, `-FPE`):

1. The engine log gets one line `saguaro: FATAL signal 11 - stack (N frames),
   saguaro_fatal_trace at 0x…:` followed by the frames (`<exe>(+0x…) [0x…]` and libc
   frames), then the process dies by the default action (the server restarts it as before) —
   the trace is what survives where a 70-100 GB pinned mapping means no core finishes.
2. Resolve a frame with `addr2line -f -C -e <exe> <frame - (the address printed -
   nm -C <exe> | grep saguaro_fatal_trace)>`; the handler address must match the binary's
   `saguaro_fatal_trace` symbol.
3. The handler must not change any answer: run a fixed prompt before and after — logits /
   tokens byte-identical (the install only registers five signal handlers).
4. A stack-overflow SIGSEGV may print nothing or ~3 frames (no `sigaltstack`) — that is the
   documented shape, not a regression.
5. HIP card: the same on an AMD build (the device-pass compile of `ik2_main.cu` is owed
   there too).

## 6. Open questions

1. The gfx1201 `-fsyntax-only` pass of `src/ik2/ik2_main.cu` (and the HIP host compile of
   the four `.cpp` mains) is owed on a ROCm box — no ROCm on this host.
2. Windows: the handler stays Linux-only (as QFN's). A Windows engine crash still relies on
   the watchdog / minidump path (GLM `generate.cpp:593-624`); whether Windows wants an SEH
   equivalent is a separate decision.
3. `mm3_lane_test` SIGILLs on this AVX1-only host — pre-existing; worth confirming it is
   expected to be AVX2-gated (the repo's AVX1 CPU rows are the IQ rows, not the EXL3 lane).
4. QFN keeps its own copy of the handler; folding it onto the shared header would mean
   `engines/qfn` including `include/maya/...` across the tree boundary — left as-is.
