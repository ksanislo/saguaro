# REPORT-qe3-gemm-autotune — first-start GEMM autotune for QFN (the k5 survey's idea 4)

Task: `PLAN-qe3-gemm-autotune.md`, the k5 survey's idea 4 (`SURVEY.md:165-195`). A first-start GEMM
autotune with a fingerprinted, persistent winner table — QEngine's *runtime* half that QFN lacked: an
autotune harness whose output is a frozen, fingerprinted file, run on the actual user's card (its clocks,
RAM tier, PCIe generation) instead of one lab card. It fills the P40 (sm_61) tuning hole — the per-card GEMM
calibration `nv_default_env()`'s sm_61 entry (which today carries only the attention switch) and
`tools/card_tests/p40_sweep.sh` would measure offline — and could ship the 9070 XT's hipBLASLt gain (+12 % on
8K reads, `SURVEY.md:183`) *without* the load-differing problem that held the shipped table back, because
this table freezes after first write and is keyed to the machine. QFN first; P40 (sm_61) and gfx1201 are the
targets. New behaviour is behind `SAGUARO_GEMM_AUTOTUNE`, **off by default**: the GPU A/B that decides
"on where measured to win" is a card batch run later on mortar / Paul, not this tree (§6).

No GPU was run anywhere in this task. No path outside the worktree was read (the plan's survey source path
`/data/llm/logs/...` is off-limits, so `SURVEY.md` was recovered from this repository's own history). No
attribution lines; one file per step commit; `git add` named the changed files only.

## 1. What changed

Eight files plus this report. The step numbers follow the task's decomposition; **step 1 was a no-code
planning step, so it has no commit** — step 0 (the survey) and step 2 (the table library) bookend the design.

| Step | Commit | Files | What |
|---|---|---|---|
| 0 | `323bc529b` | `SURVEY.md` | The k5 QEngine survey, recovered byte-for-byte from this repo's history (`68d33f147`, the survey's own commit) because the plan's source path is outside the worktree. Idea 4 is this task. |
| 2 | `4551c925b` | `engines/qfn/include/strata/prefill/gemm_autotune.hpp` (new), `engines/qfn/tests/prefill/gemm_autotune_test.cpp` (new), `engines/qfn/CMakeLists.txt` | The table as a pure, CPU-testable header + its unit test. |
| 3 | `4b1b585e2` | `engines/qfn/include/strata/prefill/gemm.hpp`, `engines/qfn/src/prefill/gemm.cu`, `engines/qfn/src/program/generate.cpp` | The engine wiring: the autotune state, the card fingerprint, the table loaded at `Gemm::init`, and the table's home named beside the expert profile. |
| 4 | `dd3f5d73c` | `engines/qfn/src/prefill/gemm.cu` | The first-start sweep and the dispatch's use of a loaded winner. |
| 5 | `f0dabce40` | `docs/SETTINGS.md` | The `SAGUARO_GEMM_AUTOTUNE` row, beside `SAGUARO_HIPBLASLT_TABLE` (the two measured-GEMM-table settings). |
| 6 | — | — | Build + the named CPU tests (§5). No fixes were needed, so no commit. |
| 7 | this | `REPORT-qe3-gemm-autotune.md` | This report. |

`serve/qfn_engine.py` owes no re-extraction: `serve/server.py` is untouched. The switch is read by the
engine's own C++ (`gemm.cu`, `generate.cpp`), not by the server.

## 2. The table (`gemm_autotune.hpp`)

A pure header — no CUDA, no QEngine code copied (the policy is re-stated from the survey's description of
QEngine's `comm_cache.h`, so no MIT notice travels).

- **Format.** One header line `STRATA_GEMM_AUTOTUNE_V1 <gpu> <driver> <build>`, then one row per measured
  winner: `<phase> <dtype> <n> <k> <ldy> <t> <variant> <ms>`. The key is `(dtype, n, k, ldy, t)`; `phase`
  (`prompt` / `decode`) is provenance only. `variant` is the backend's token (§4).
- **Fingerprint gate.** The header's `<gpu> <driver> <build>` must equal this machine's, or the load fails
  and the caller re-measures — a table measured on another card, driver or library build is not this
  machine's answer. `build` is the engine version plus the cuBLAS / hipBLASLt runtime version it belongs to
  (a solution id belongs to its library build exactly as the shipped hipBLASLt table's header gate scopes
  it). This is QEngine's `comm_cache.h` discipline, re-stated.
- **Atomic save** (temp name + rename: a reader never sees half a table), **`add_if_absent`** (the first
  process to tune a key writes it; a later start never re-tunes it — QEngine's write-once rule), and a
  **lookup** of exact shape + nearest `t` bucket, ties to the smaller bucket (the shipped hipBLASLt table's
  `closest()` rule).
- **`beside_profile()`** names the table's home beside the expert profile (`gemm-autotune.txt`, the
  `prefill-pipe.txt` pattern). **`sweep_shapes()`** lists the dense projections of both model shapes
  (Flash-Next and Qwen4) at the prompt's chunk sizes (T 512, 2048) and the decode's window sizes (T 1, 8).

## 3. The engine wiring (`gemm.cu`, `generate.cpp`)

- `generate.cpp:5244-5250` — when `SAGUARO_GEMM_AUTOTUNE=1`, the table's home is named beside the expert
  profile (`--expert-profile-save` if given, else `--expert-profile`) via `gemm_autotune_set_table_path`
  (`gemm.hpp:138`, `gemm.cu:792`). No profile means no home, so the switch stays off with a line saying why.
- `autotune_state()` / `autotune_switch()` / `autotune_winner()` / `autotune_fingerprint()`
  (`gemm.cu:235-294`) — the process-wide state, the switch, the winner lookup (read-only once loaded, so no
  lock on the read path), and the card's fingerprint (name + `sm_`/`gfx` arch, driver version, engine
  version + library runtime).
- `autotune_init(handle, stream)` (`gemm.cu:302`) — once per process at `Gemm::init` / `init_external`:
  reads the fingerprint, loads the table when it is this machine's (one line: N winners, the fingerprint,
  the path), else runs the first-start sweep. A second, different card in the process refuses the table (one
  file cannot key two). It holds the state's mutex across the sweep, so the sweep touches the table without
  locking: `mode` stays 0 until the sweep is over (no reader can race it) and a release-store to `mode` 1
  publishes the finished table.

## 4. The sweep and the dispatch (`gemm.cu`)

**The sweep** (`autotune_sweep` dispatcher `gemm.cu:1960`; CUDA `:1834`, HIP `:1710`) measures this card's
GEMM variants per shape and writes the winners. Each shape gets its own buffers and a deterministic
non-zero pattern; the conversions a variant needs are inside the timed region (the production call pays
them); 2 warmups then 3 event-timed reps; `add_if_absent` + save per row. A table is written even when no
shape had a choice (an empty table with the right fingerprint), so later starts load it instead of
measuring again.

What each backend measures — only the choice a card's default policy actually leaves:

- **CUDA BF16** on 7.0-7.4: cuBLAS's BF16 call (`cublas`) against the FP16 tensor-core route (`fp16tc`).
  Every other card has one BF16 route per shape (sm_80+ native BF16 tensor cores; Pascal's FP32 route is
  unconditional — cuBLAS has no BF16 GEMM for it, #395), so no row.
- **CUDA FP16** on a pre-sm_75 build's Pascal (6.0-6.1): the FP16 call (`fp16`) against the FP32 route
  (`fp32`), but only where `dense_f32_min_t` says the two kernels' sums agree bitwise (the route's own
  gate) and the token bucket reaches it. This is the P40 hole: which dense projections answer with the
  FP16 call or the FP32 route — Flash-Next's 10240 x 2560 and 12288 x 2560 (min_t 256) and 6144 x 2560
  (min_t 512), at the prompt's chunk sizes.
- **HIP**: hipBLASLt's heuristic solutions (`lt<id>`, up to 16 per shape) against the plain hipBLAS call
  (`default`, the engine's fallback when no solution resolves), behind the tuner's gates (solution state,
  workspace) and a finiteness sample of the output. This is what gfx1201 has no shipped table for.

**The dispatch** consumes a loaded winner (the nearest token bucket answers), every production gate
standing — a winner only ever moves a shape onto a route this build already runs:

- `Gemm::bf16()` (`gemm.cu:1277`): `fp16tc` / `cublas` on 7.0-7.4 only, where the route runs (`N > 1`, no
  accumulating `beta`), and `tc_hold_` (from `SAGUARO_BF16_TC_SKIP`) is respected.
- `Gemm::f16()` (`gemm.cu:1398`, pre-sm_75 Pascal only): `fp32` takes the FP32 route without
  `SAGUARO_DENSE_F32`; `fp16` keeps the FP16 call whatever the route measured. The bitwise `min_t` gate is
  unchanged — below it the two kernels' sums differ and the FP16 call runs.
- `resolve_hipblaslt_algo()` (`gemm.cu:510`): `default` refuses hipBLASLt for the shape; `lt<id>` is that
  solution, through the existing per-solution gate (availability, `matmulIsAlgoSupported`, workspace). With
  no winner the packaged table's row still answers, as before.
- `create_hipblaslt_state()` (`gemm.cu:443`): with the switch on, the state runs even when the packaged
  table is missing or does not load, so the measured winners drive hipBLASLt on a card the package ships
  no table for. Without the switch, every case is the plain hipBLAS answer it was.

The variant tokens (`fp16`, `fp32`, `fp16tc`, `cublas`, `default`, `lt<id>`) are parsed by
`gemm_autotune::parse_lt_variant`; an unrecognised token on a read path falls back to the default, never to
a wrong kernel.

## 5. Checks run here (CPU-only, one module at a time)

Build host: mangonel, 40 cores, CUDA 13.1 (`/usr/local/cuda-13.1/bin/nvcc`), all builds at `nice -n 19`.

- **CUDA sm_75 build** (`-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`): `saguaro-qfn` links;
  `gemm.cu` compiles clean (no new warnings — the only ones in the tree are the pre-existing `#177-D`
  unreferenced-function notes in `moe_fused_iq.cu`). What this build covers: the table mechanism, the
  autotune state / fingerprint / init, the CUDA BF16 sweep path (`cublas` / `fp16tc`) and the `bf16()`
  dispatch. What it does **not** compile: the pre-sm_75-gated FP16 FP32 route (its sweep measurement and the
  `f16()` dispatch — the P40's main path) and the HIP path. mangonel's CUDA 13.1 supports sm_75 and newer
  only (Pascal / Volta were dropped), so the pre-75 (sm_60/61/70) build the P40 needs cannot be produced
  here; it wants CUDA 12.x and is left to the manager (§6).
- **`gemm_autotune_test`** (the feature's unit test): 50 checks, 0 failures; clean under
  `g++ -std=c++20 -Wall -Wextra -Werror`; passes under ctest.
- **`tuning_header_arch_family_test`** and **`nv_defaults_test`** (the adjacent pure tests, run as
  regressions — the autotune table is keyed by arch family and sits beside the sm_61 defaults they cover):
  both pass under ctest.
- **HIP path**: reviewed by eye against `tools/hip/tune_hipblaslt.cpp` (the offline tuner this mirrors —
  heuristic enumeration, the state/workspace gates, the finiteness sample, the event timing). **There is no
  ROCm / `hipcc` in this sandbox, so the HIP code is not compiled here.** A real gfx1201 HIP build is the
  manager's (§6).

No GPU test was run. `gemm_f32_parity` (the FP32 route's bitwise gate, which belongs to the cuBLAS build)
is a GPU test and is left to the manager.

## 6. Measurement note for the manager — the card A/B

`SAGUARO_GEMM_AUTOTUNE` is **off by default**. The plan's "on where measured to win" is deferred to your
card batch, because the sweep changes which kernel answers a shape and **across machines the answers can
differ at near-ties** — the same reason the shipped hipBLASLt table was held back. Any A/B that turns this
on must carry an answer-identity gate, not just a speed number.

What to measure, on **P40 (sm_61)** and **gfx1201**:

1. **The switch A/B**: `SAGUARO_GEMM_AUTOTUNE=0` (the default GEMMs) against `=1` (the first-start sweep,
   then the measured winners). On the first armed start the engine measures and writes
   `gemm-autotune.txt` beside the expert profile; later starts load it. Confirm the one-line start-up
   messages (`gemm autotune: N winners measured …, saved to …` then `… N winners for <gpu>, driver …,
   build …; the measured GEMMs run`).
2. **P40**: this needs a **pre-sm_75 build** (`CMAKE_CUDA_ARCHITECTURES` naming sm_60/61/70, on CUDA 12.x —
   mangonel's CUDA 13.1 dropped Pascal/Volta, so it cannot produce one here, §5); the FP16-vs-FP32 route
   code the P40 exercises is gated behind that build. Then the `tools/card_tests/p40_sweep.sh` pattern — 5
   interleaved on/off pairs per switch, a noise arm, and the greedy-token identity gate. The P40-relevant
   choices the sweep measures are the dense projections' FP16-vs-FP32 routes where `dense_f32_min_t` is
   non-zero and T reaches it — 10240 x 2560 and 12288 x 2560 (min_t 256) and 6144 x 2560 (min_t 512), at
   T 512 / 2048; re-run `gemm_f32_parity` with your cuBLAS build, since that route's bitwise gate is
   cuBLAS-version-specific.
3. **gfx1201 / 9070 XT**: `tools/hip_syntax_check.py --rocm <install> --arch gfx1201` over the HIP sources
   first (the check the survey names, `SURVEY.md:188` — it runs ROCm's clang `-fsyntax-only`, host and device
   passes, no GPU; neither ROCm nor an AMD card is in this sandbox, §5), then a real gfx1201 HIP build, then
   the hipBLASLt-table A/B through the new cache — `ref/reports/REPORT-qfn-amd.md:169-180`'s table A/B
   reproduced, now with the machine-measured winners driving `resolve_hipblaslt_algo` instead of only the
   packaged table.
4. **Answer identity**: `tools/qfn/kl.py` (the KL harness) and the greedy-token identity gate on both
   cards. A shape whose winner changes the answers at a near-tie must not be turned on.

**Decision**: turn `SAGUARO_GEMM_AUTOTUNE` on by default (or per-card via the config's `"env"`) where the
A/B shows a speed win **and** the answers stay identical. Until then it stays off and the default GEMMs run.

## 7. Open questions

1. **Default on or off per card?** This report leaves it off everywhere; the §6 A/B decides. A per-card
   default (like `SAGUARO_SM75_STACK`'s) would need the winner table shipped in the package, which is a
   different mechanism from the first-start sweep.
2. **Two code paths are not compiled in this sandbox.** The HIP path (no ROCm — no `/opt/rocm`, no `hipcc`)
   and the pre-sm_75-gated FP16 FP32 route (mangonel's CUDA 13.1 dropped Pascal / Volta, so the pre-75
   build the P40 needs cannot be produced here). Both are owed before the card A/B:
   `tools/hip_syntax_check.py --rocm <install> --arch gfx1201` and a real gfx1201 HIP build for the AMD
   side, and a CUDA 12.x pre-75 (sm_60/61/70) build for the P40.
3. **Fingerprint staleness.** A driver or cuBLAS / hipBLASLt update changes the `build` token, so the table
   is refused and re-measured on the next start. Is that the wanted policy (always this library's answer),
   or should a near-match be honoured with a warning?
4. **How many variants to measure.** The CUDA sweep measures only the default policy's own choice (BF16 on
   7.0-7.4; FP16-vs-FP32 on pre-75 Pascal). It does not measure parity-gated opt-ins (e.g. `fp16tc` on
   7.5, which `SAGUARO_BF16_TC=1` gates for a reason) — those change the answers and are not this
   mechanism's to turn on. Confirm that scope is right.
5. **Workspace match.** The sweep measures with a 32 MiB workspace, matching the engine's runtime
   workspace (32 MiB). On a card configured with a different workspace, a measured solution could be
   rejected at runtime (a safe fallback to the default, but not the measured winner).
6. **Two cards in one process.** A layer split across two different cards refuses the table (one file
   cannot key two fingerprints) and stays off. That is the intended conservative behaviour; confirm it is
   acceptable for split rigs rather than keying the table per device.

## 8. Run-rule notes

- No GPU run of any kind (no CUDA/HIP test binary, no engine run, no `nvidia-smi` load). The GPU A/B is
  the manager's card batch (§6).
- No path outside the worktree was read or written. `SURVEY.md` came from this repo's own git history
  (`68d33f147`), not the plan's out-of-worktree source path. Scratch and build output stayed in
  `./scratch/qe3/`.
- `serve/qfn_engine.py` was not hand-edited (and owed no re-extraction — `serve/server.py` is untouched).
- Commits carry no attribution lines; `git add` named the changed files only. This report is added with
  `git add -f` (the house way: `REPORT-*.md` rides in the shared `info/exclude`).