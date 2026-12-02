# Contributing to Saguaro

Reports and pull requests are welcome. These are what helps most.

## A speed report or a new machine

Open an issue with:

- **`./saguaro.sh --bench`** (Saguaro stopped) **then `./saguaro.sh --report`**, and attach `saguaro-report.txt`. Windows:
  `START-SAGUARO.bat --bench` / `--report`. The report includes the bench results.
- **A build from source without the installer** is fine too. Send the same things by hand:
  - the exact engine command and environment (`SAGUARO_GLM_*` settings);
  - GPUs (model, VRAM, PCIe generation and width as `nvidia-smi` shows them), CPU, RAM, disk;
  - model and context length;
  - the engine log's `glm fast:`, `glm split`, `glm stat:` and `glm spec:` lines.

  For numbers comparable with the [speed tables](docs/BENCHMARKS.md#how-fast-is-it), measure the way `--bench` does: three questions of 256 tokens,
  greedy, thinking off, one short warm-up first; prefill (reading the prompt) at 2048 and 8192 tokens.

Name your Saguaro version (`VERSION`, or the commit). Say what you measured and what you didn't.

## A bug

Run `./saguaro.sh --report` right after the failure and attach `saguaro-report.txt`. If the engine stopped, add the end
of its log (the `.log` next to your `saguaro-*.json`).

## Upstream (Project Maya) intake

Upstream comes in by content, in batches, not by git merge. **The Maya engine's Qwen path is gone** (T8a/T8b): drop
every upstream hunk that touches it - the `qwen4exp` driver in `src/program/generate.cpp`, the Qwen-only
`src/core/{session,mtp,verify,layer,native_dense,native_head}` files, `src/prefill/prefill.cpp`, the ple / qsa / gr /
gdn / ngram kernels with their parities, and the matching CMake targets - instead of re-adding them. Qwen3.8-Flash-Next
and its CYBER-FROST quant run on `engines/qfn` (`saguaro-qfn`), which upstream does not have.

## A pull request

- **Base it on `main`** and keep it to one topic.
- **Measure before and after** on your hardware, same harness, and put the numbers in the description. If the
  output changes (it can: which expert runs on the CPU or the GPU changes the last bits), say so.
- **New settings** are `SAGUARO_GLM_*` environment variables, off or at today's behaviour by default unless measured
  better, with a row in [docs/SETTINGS.md](docs/SETTINGS.md).
- **AMD (HIP) and other backends:** keep NVIDIA's code path unchanged (`#if defined(MAYA_USE_HIP)`). AMD is a supported
  platform: a change that breaks the AMD build is a regression. We test on an RX 9070 XT (gfx1201, ROCm 7.1); for other
  AMD GPUs we merge on your measurements once NVIDIA builds and behaves the same.
- **A new CUDA call needs its AMD mapping.** The AMD build compiles the same sources with
  `include/maya/hip_compat/` forced in. A CUDA runtime or cuBLAS name without a `#define` there breaks every AMD build,
  as v1.0.21 did. `python tools/check_hip_compat.py` names any missing one. What only a compiler sees (a member a
  HIP stub lacks, an inline-asm constraint) needs ROCm's clang: `python tools/hip_syntax_check.py --rocm <ROCm>` runs
  every HIP source through it with `-fsyntax-only` (no AMD GPU needed; a copy of ROCm's clang and headers is enough,
  see the tool's help), and `tools/test_hip_compat.py` runs it for gfx1201 and gfx1100 when
  `SAGUARO_HIP_SYNTAX_ROCM` is set.
- **Every push and pull request runs the checks** (GitHub Actions, `.github/workflows/tests.yml`), with no GPU needed:
  - the AMD-mapping check;
  - the server tests;
  - the installer and tools tests.
  
  A pull request is merged only when they pass.
- **Before merging, we build every NVIDIA target** and run on Tesla V100s (one GPU and two):
  - the engine's parity tests (`glm_*_parity --selftest`);
  - a decode / prefill A/B;
  - the server end to end.
- **Areas where help is welcome:**
  - decode speed when every expert fits in VRAM (kernel launches and host waits dominate there);
  - Windows with NVIDIA GPUs;
  - AMD;
  - consumer GPUs from 12 to 32 GB;
  - docs.

Every merged change ships in a release (`CHANGELOG.md`), with credit.
