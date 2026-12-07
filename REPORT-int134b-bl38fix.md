# REPORT-int134b-bl38fix — bl38's two fixes: the `q8_coal_init` capture crash (release blocker) and the autotune table's var dir

Task: `PLAN-int134b-bl38fix.md` — the two fixes the int-134b card A/B (bl38) found. The plan cites
`plans/q1/int-134b/CARD-RESULT.md` as its source; that file is in neither this tree nor the base
`33e11cb66`, so the plan's own text is the whole record of both findings and this report cites it as given.
Base: `saguaro/int-134b` = `33e11cb66`; branch `saguaro/q1-int134b-bl38fix`. **No GPU was run anywhere in
this task** — an sm_75 CUDA build and the off-card checks only (§4); the 9070 XT card A/B that proves step 1
at runtime is the manager's (§5). No attribution lines; one commit per step; `git add` named the changed
files only; this report rides `git add -f` (the house way: `REPORT-*.md` is in the shared `info/exclude`).

## 1. What changed

Two commits plus this report.

| Step | Commit | Files | What |
|---|---|---|---|
| 1 | `6a7a80f81` | `engines/qfn/src/kernels/cuda/fused_gr.cu`, `engines/qfn/include/strata/kernels/fused_gr.hpp`, `engines/qfn/src/core/verify.cpp`, `engines/qfn/metal/src/engine/setup_host.cpp`, `engines/qfn/src/kernels/fused_gr_bench.cpp` | Push `SAGUARO_HC_Q8_COALESCED` into `g_q8_coal` once at engine init (`Verifier::init`), outside any graph capture, instead of lazily from `launch_q8_t`; the switch-off path copies no symbol at all. |
| 2 | `e6d7bdaa0` | `engines/qfn/include/strata/prefill/gemm_autotune.hpp`, `engines/qfn/src/program/generate.cpp`, `engines/qfn/tests/prefill/gemm_autotune_test.cpp`, `docs/SETTINGS.md` | Home `gemm-autotune.txt` in the config's var dir (`--session-dir`'s parent) instead of beside the expert profile; new pure helper `table_home` + five unit tests. |
| report | this | `REPORT-int134b-bl38fix.md` | This report. |

`serve/` is untouched — both fixes are in the engine's C++ — so `serve/qfn_engine.py` owes no re-extraction.

## 2. Step 1 — the release blocker: `q8_coal_init` inside the graph capture (bl38, 9070 XT)

**The crash.** QFN Qwen4 from int-134b exited on the **first chat request** on the 9070 XT, even with
`SAGUARO_HC_Q8_COALESCED` at its default `0`:

```
q8_coal_init: cudaMemcpyToSymbol failed: operation would make the legacy stream depend on a capturing blocking stream
fused_gr_read_multi q8: operation failed ... during capture
```

then `exit(1)` (`fused_gr.cu:2356-2357`).

**Root cause.** bl38's `q8_coal_init()` was called lazily from `launch_q8_t`, which runs **inside the
verifier's window-graph capture**. The Q8 read is `fused_gr_read_multi`'s `launch_q8` path
(`fused_gr.cu:2352-2353`, taken whenever `a[0].q8_down && a[0].q8_up`), and Qwen4 always has that read on
(`native_dense.cpp:57`: `if (::strata::geo::kQwen4) return true;` — `SAGUARO_HC_Q8` is forced for Qwen4 on
every card). `cudaMemcpyToSymbol` on the legacy stream is refused by HIP while a capture is live, and the old
function copied **unconditionally** (`val = 0` when the switch was off), so even the default-`0` path made the
failing call. The error stayed last, and `fused_gr_read_multi`'s `cudaGetLastError` check turned it into the
exit. (The old `static const int done` guard was also once *per process*, not per device.)

**The fix — where the init now runs.** `q8_coal_init` is now called exactly once per card, at engine init,
outside any capture:

- New definition `fused_gr.cu:2311-2324` (outside the anonymous namespace, beside `fused_gr_set_fast`),
  exported through `STRATA_FUSED_GR_API` (`fused_gr.cu:3183`), declared at `fused_gr.hpp:81`.
- Called from **`Verifier::init` (`verify.cpp:814`)**, right after `fused_gr_check()` (`:813`) and before
  `fused_gr_persist_init()` (`:815`) — i.e. where the engine's other kernel tables are initialised at
  startup, after `cudaGetDevice(&device_)` (`:811`). `Verifier::init` runs unconditionally for every stage at
  serve start (`generate.cpp:11226`), so the symbol is set before the first request and before any capture.
- **Per device and idempotent** (`static bool done[64]`): a layer split's stages each push their own card's
  symbol.
- **The off path copies nothing.** Unless `SAGUARO_HC_Q8_COALESCED=1`, the function returns without any
  `cudaMemcpyToSymbol`, so `g_q8_coal` (`fused_gr.cu:1643`) keeps its device default `0`. The T4 box — and
  every config that has not opted in — runs the 2-byte Q8 read byte-for-byte as bl38 shipped it: the plan's
  "keep the T4 path unchanged." (bl38's off path *did* copy, a `val = 0` through the very call that crashed.)
- The lazy call is gone from `launch_q8_t`; `fused_gr.cu:2249-2251` is now the comment saying the switch is
  pushed at init and never from a launch path. The kernels still read the symbol via `q8_coalesced()`
  (`fused_gr.cu:1644`).
- `fused_gr_bench.cpp:67` pushes the switch itself at start-up: the bench drives the real kernels, so bl38's
  test 3 `=1` parity arm still exercises the coalesced loader (it would otherwise have run the 2-byte path
  and "passed" without testing it).
- Metal: a no-op stub beside `fused_gr_check` (`setup_host.cpp:60`) — the coalesced loader is CUDA/HIP-only,
  and the Metal link gets its definition (the qe3 review's "house pattern" note).

## 3. Step 2 — `gemm-autotune.txt` follows the config's var dir

**The bug.** With `SAGUARO_GEMM_AUTOTUNE=1` the table's home was named *beside the expert profile* (qe3's
`beside_profile` design), so a test config that reuses a production expert profile
(`--expert-profile /opt/llm/saguaro/var/models/Qwen4-35B-A3B/...`) wrote `gemm-autotune.txt` into the
**production** var dir even though the run carried its own var/sessions paths.

**The fix.** The table's home is now the config's var dir — the folder `--session-dir` sits under:

- New pure helper `gemm_autotune::table_home(session_dir, profile_path, name)` (`gemm_autotune.hpp:266`):
  the home is `--session-dir`'s **parent**. The setup keeps sessions in `<var>/sessions`
  (`tools/test_setup_qfn.py:1656-1662`: `--expert-profile <var>/expert-profile.bin`, `--session-dir
  <var>/sessions`), so the table lands beside `expert-profile.bin` in `<var>` — and **not** inside
  `<var>/sessions`, whose folder counts "every file in it" toward its GiB cap and evicts "a file not written
  or resumed for max_age" (`session_dir.hpp:118-120`); a table placed there would be capped and could be
  evicted as stale.
- `generate.cpp:5414` now passes `o.session_dir`. No `--session-dir` → the expert profile's folder stands,
  exactly as before (`table_home` falls back to `profile_path`'s parent). Neither anchor → `""`: no persistent
  home, the switch stays off with its line, unchanged from qe3.
- A standard setup config sets both flags under the same `<var>`, so its table location is unchanged; the fix
  only moves the table when the profile's folder and the config's var dir differ — exactly the A/B case.
- Five unit tests (`gemm_autotune_test.cpp:196-214`, off-card): the var-dir preference over a production
  profile, the folderless-`--session-dir` fallback, and both no-home cases. The suite is now **55 checks,
  0 failures**.
- `docs/SETTINGS.md:2350` updated (its row said "beside the expert profile"). `CHANGELOG.md:51` is left
  alone: it is the historical entry for a shipped release.

## 4. Checks run here (CPU-only, one module at a time)

Build host: CUDA 13.1 (`/usr/local/cuda/bin/nvcc`, V13.1.115 — its oldest architecture is sm_75), every
build at `nice -n 19`, NEW build dir `scratch/build-bl38fix`, llama.cpp fetched at the pin by the setup's own
getter, the sanctioned `/opt/llm/saguaro/.venv` python/cmake/ninja.

- **QFN sm_75 build** (`tools/qfn/build.sh scratch/build-bl38fix --arch 75`): `saguaro-qfn` links.
  `fused_gr.cu` compiles in **both** geometry namespaces (`geo_flash`, and `geo_qwen4` via
  `fused_gr_qwen4.cu`) — the cross-namespace `cudaMemcpyToSymbol(g_q8_coal, ...)` and the new `KGX` entry are
  fine. The step-2 incremental rebuild (`gemm.cu` + `generate.cpp` + relink) is green too; the only warning
  `generate.cpp` emits is the pre-existing unused `w` at `:17529` (not from this change). What the build does
  **not** cover: the HIP path and any runtime behaviour — step 1's crash is a HIP-during-capture runtime
  failure, so the sm_75 build proves it compiles, not that the 9070 XT survives (§5).
- **`fused_gr_bench`** target: compiles + links (step 1's bench call). Not run — it is a GPU test (§5).
- **`gemm_autotune_test`**: passes under ctest — 55 checks, 0 failures (the five new `table_home` checks all
  pass; the existing `beside_profile` checks still pass).
- **`tools/check_hip_compat.py`**: rc 0 — every CUDA runtime name step 1 uses (`cudaGetDevice`,
  `cudaMemcpyToSymbol`, `cudaGetErrorString`) already has a HIP mapping, no inline PTX, no void\* arithmetic.
- **`tools/check_pre75.py`**: rc 0 (181 Pascal-tier sources) — no new sm_70+ intrinsic outside a guard.
- **`tools/hip_syntax_check.py`**: not runnable here — it needs ROCm's clang (`--rocm`), and this host has no
  ROCm (`/opt/rocm` absent); the repo's own `test_hip_compat.py` skips it when `SAGUARO_HIP_SYNTAX_ROCM` is
  unset. A real gfx1201 HIP build + syntax check is the manager's (§5).

No GPU test was run.

## 5. GPU / card tests left to the manager

1. **The bl38 release-blocker A/B on the 9070 XT (gfx1201)** — the exact scenario that died: int-134b build,
   Qwen4, the first chat request. Expect **no** `q8_coal_init: cudaMemcpyToSymbol failed` /
   `fused_gr_read_multi q8` exit, with `SAGUARO_HC_Q8_COALESCED` unset/`0` (the default — the off path now
   copies nothing) **and** `=1` (the symbol pushed at `Verifier::init`; the coalesced loader runs). Then a
   layer-split run, where each stage's `Verifier::init` pushes its own card's symbol.
2. **HIP build + syntax**: a real gfx1201 HIP build, and `tools/hip_syntax_check.py --rocm <install> --arch
   gfx1201` over the HIP sources (step 1 touches a HIP-compiled TU; there is no ROCm here, §4).
3. **Q8 read parity (bl38's test 3)**: `fused_gr_bench --qwen4` on the card, `SAGUARO_HC_Q8_COALESCED=0`
   against `=1`: the Q8 hashes bitwise identical (the `=1` arm now reaches the coalesced loader through
   `q8_coal_init` at bench start, `fused_gr_bench.cpp:67`).
4. **The T4 path unchanged (step 1's guarantee)**: on a CUDA card with the switch unset, the Q8 read's hashes
   match the bl38 build's (the off path copies nothing; `g_q8_coal` keeps its device default `0`).
5. **Step 2 on a test config**: `SAGUARO_GEMM_AUTOTUNE=1` with a test config (`--session-dir
   <test>/var/sessions`, `--expert-profile <production>/expert-profile.bin`): `gemm-autotune.txt` appears at
   `<test>/var/gemm-autotune.txt`, **not** in the production var dir; a second start loads it (the
   fingerprint line). Also confirm a config with no `--session-dir` still writes beside the profile.

## 6. Run-rule notes

- No GPU run of any kind (no CUDA/HIP test binary, no engine run, no `nvidia-smi` load). The card A/B is the
  manager's (§5).
- No path outside the worktree was read or written. The build used the sanctioned interpreter
  (`/opt/llm/saguaro/.venv/bin/python`, with its cmake/ninja) and the system nvcc (`/usr/local/cuda`), per the
  plan's own build recipe. Scratch and build output stayed in `./scratch/` (`build-bl38fix/`,
  `build-bl38fix.log`, `build-step2.log`, the commit-message files). One stray `cat /proc/loadavg` probe was
  refused by the permission layer before anything was read, and was not retried.
- `serve/qfn_engine.py` was not hand-edited; `serve/` is untouched, so no re-extraction is owed.
- Commits carry no attribution lines; `git add` named the changed files only (step 1: five files; step 2:
  four). This report is added with `git add -f` (the house way: `REPORT-*.md` rides in the shared
  `info/exclude`, `/data/llm/maya/.git/info/exclude:597`). The plan file itself stays uncommitted (also
  excluded).