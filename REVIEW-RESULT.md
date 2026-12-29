# REVIEW-RESULT-ling-doorbell-144

Verdict: MERGE-WITH-NITS

Reviewed `git diff 903d99abfc..HEAD` (three commits: `d06f45773e` the publish kernel, `36d8ce87ae` the port
behind `SAGUARO_LING_DOORBELL`, `09e97c83a1` the REPORT) against PLAN-ling-doorbell-144.md and
REPORT-ling-doorbell-144.md. CPU-only, no GPU of any kind touched: no test binary, no engine, no card query.

## Verdict basis

The port is a faithful copy of the QFN expert doorbell, the off path is byte-identical, and every plan item
is done. The nits are one env-parsing edge shared with the family's existing switches and two items the report
itself flags for the manager; none blocks a merge.

## Findings by severity

### Correctness (none found)

- **The off path is byte-identical** (the brief's binding check). Every new statement is gated on
  `doorbell_` (`ling_model.cu:1233-1245` the env read prints nothing and leaves `doorbell_ = 0`; `:1941-1962`
  the mapped regions are allocated only when on; `:3017-3022` the frees are null-guarded; `:4210-4215`,
  `:4324-4340`, `:4361-4369`, `:4372-4373` the single-row path and `:6687-6691`, `:6791-6809`, `:6825-6838`
  the window path each take the original statements verbatim under `doorbell_ == 0` / `doorbell_ != 1`, and
  the new `rp` / `packs` / `hcur` selectors resolve to the original pointers when off). Verified by reading
  every hunk; no behaviour with the switch unset changes.
- **The publish kernel copies the reference exactly** (`ling_kernels.cu:2712-2743`): payload stores, then
  `__threadfence_system()`, then `__syncthreads()`, then thread 0's volatile in-memory increment, then the
  HIP-only second fence under `#if defined(__HIPCC__)` - term for term QFN's
  `engines/qfn/src/kernels/cuda/elementwise.cu:317-333` (re-read here; the quote is accurate). The in-memory
  increment (not a passed literal) is right for graph capture (`elementwise.cu:188-191`, re-read). The word
  counts are exact: `RoutePack` is 96 B and `RoutePackWin` 384 B, both pure int/float arrays with no padding
  (`ling_kernels.cuh:132-136, 172-176`), so `sizeof/4` drops nothing and the check-mode `memcmp` against the
  raw D2H bytes compares like with like.
- **The poll copies the reference's shape** (`ling_model.cu:4140-4159`): volatile ring read, per-iteration
  `cudaEventQuery` driver call, and three exits - stream complete without the ring (`q == cudaSuccess`,
  `:4150-4152`), `host_stop_` (`:4153-4155`), a 60 s deadline (`:4156-4158`) - so a dead card never spins for
  ever, the property the plan asks of it. The ring comparison `(int32_t)(*seq - want) >= 0` is wrap-safe.
  `session.cpp:1156-1198` and `gpu_queues.hpp:1-6` re-read; the quotes in report §1 are accurate.
- **Ring accounting is consistent.** One publish kernel and one `doorbell_wait` per `ffn_moe_decode` /
  `ffn_moe_decode_win` call, and both sit after the `!use_lane` / `n_res == n_expert` early returns
  (`ling_model.cu:4259-4298`, `:6731-6763`), so a layer that does not publish never waits and vice versa;
  `db_rings` counts per `Gpu` exactly what the kernel increments on that `Gpu`'s own mapped seq. The publish
  block is inside the lane path in both functions (verified by reading the control flow around
  `:4324-4340` and `:6791-6809`), so `doorbell_wait` can never run without a publish.
- **Sizes match the allocations**: `h_route_win_db` is `route_packs` packs (`:1953`) and `nrow <= route_packs`
  (`:1894`, `:6655`); `h_cur_db` is `Wcap * E * 4` (`:1955`) and the win path's `W <= Wcap` (`:1822`,
  `kMaxWin = 4`, `ling_model.hpp:312`) - same bounds the base `h_cur` / `h_route_win` copies use.
- **Check mode (2) is sound**: both hand-offs run (the `s_d2h` copies under `doorbell_ == 2` at `:4335-4339`,
  `:6803-6808`), the ring is waited first, then `ev_d2h` is synced and the packs and `cur` are `memcmp`ed
  (`:4364-4369`, `:6829-6835`); a mismatch throws with the layer number. `gp.cur` cannot change between the
  `ev_norm` capture of the `s_d2h` copy and the publish kernel on `s` (nothing writes `cur` between them on
  `s`; the next write is `finish_add`'s `add2_rmsnorm_q8`, later), so the two hand-offs carry the same bytes
  by construction - the check proves it per layer on the card.
- **No lock, thread or stdout hazard**: `doorbell_wait` takes no lock and reads `host_stop_` with a relaxed
  atomic load; the only new stderr output is one line at load (`:1238-1243`), nothing per step; no nested
  acquire anywhere in the diff.
- **Generated file**: `serve/qfn_engine.py` is untouched. `serve/env_switches.py` (the one generated file
  changed) carries exactly the one new line, and `tools/gen_env_switch_table.py --check` passes (re-run here,
  rc 0).
- **No path outside the repo, no secrets** in the diff.

### Nits (none blocking)

1. `ling_model.cu:1235` - `SAGUARO_LING_DOORBELL=` (empty string) parses to mode 1 (`e[0] != '0'` is true for
   `'\0'`), as do garbage/negative values. This is the family's existing convention (the sibling
   `SAGUARO_LING_STEP_PROFILE` parses `e != nullptr && e[0] != '0'` at `:1226-1227`, same edge), so it is
   consistent, not a deviation - noted only so the manager knows an empty value enables the doorbell.
2. The report's commit vs ref/RULES.md 12-28 (REPORT- files not committed into the branch's tree): the report
   itself flags this, follows the branch's standing pattern (prior reviews `827fdf2141`, `6ff8ee74e7` did the
   same), and leaves the keep-or-drop call to the manager. Flagged here as the manager's, not the coder's.
3. The 60 s deadline in `doorbell_wait` (`:4156`) and the single-block publish shape are the report's own open
   questions (§6) - card measurements, correctly deferred to the manager.

### D-069

Clean: no decision anywhere keys off a card's product name. `gfx1201` / `RDNA4` / `P40` / `9070 XT` appear in
the diff only in comments and the report's provenance prose; the code branches on `__HIPCC__` and the env
switch, and the figures come from the card at load.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Read the QFN reference (doorbell, gpu_queues.hpp) and quote it with file:line for CUDA and HIP (memory flags, fences) | done - report §1, committed in `09e97c83a1`; the quotes re-verified here against `engines/qfn/src/core/layer.cpp:4676-4680`, `engines/qfn/src/kernels/cuda/elementwise.cu:188-215, 317-333`, `engines/qfn/src/core/session.cpp:1156-1198`, `runtime/mem/include/saguaro/mem/gpu_queues.hpp:1-6` (no file change was required; the deliverable is the quotes, which are committed) |
| 2 | Port it to Ling's step, both programs: routes and `gp.cur` written by the compute stream's own kernel(s) into pinned host memory, then the flag; CPU polls with the watchdog's checks; no other queue between two layers of a step; `s_copy` keeps the uploads; `step_rows` / the verify windows the same way | done - `36d8ce87ae`: the publish kernel (`ling_kernels.cu:2712-2743`, `.cuh:179-190`), the port in both `ffn_moe_decode` (`ling_model.cu:4324-4340`) and the `step_rows` window path `ffn_moe_decode_win` (`:6791-6809`), the poll `doorbell_wait` (`:4140-4159`) with the stream-end / stop / deadline exits; `s_d2h` carries no hand-off when on (every `s_d2h` site grepped: `:4210-4212`, `:4326-4328`, `:6687-6689`, `:6792-6795` are all gated); `s_copy` untouched; both programs (saguaro-ling, the model host) share this one `LingModel` code, as the plan says |
| 3 | Behind `SAGUARO_LING_DOORBELL`, off until measured; the same bytes either way (a check mode that compares both hand-offs) | done - `36d8ce87ae`: the switch read once at load (`:1233-1245`), default 0, the load line per RULES, check mode 2 with the per-layer `memcmp` throws (`:4364-4369`, `:6829-6835`); env plumbing `config/env_reads_allow.txt:2222`, `serve/env_switches.py:1393` |
| 4 | `SAGUARO_LING_STEP_PROFILE`'s `wait` stays comparable | done - `36d8ce87ae`: the `wait` ProfMark wraps the event sync (off) or the CPU's poll (on) at `:4358-4363` and `:6825-6836`; the same landing either way |
| - | REPORT-ling-doorbell-144.md with exact card commands | done - `09e97c83a1`, §5 carries the rebuild and the three ordered runs (a/b/c) with the env prefixes and what each must show |

Nothing missing, nothing deferred by the coder. No test was changed from "answered" to refused/fails and no
assertion weakened (no test file is touched by the diff; the plan names no test module - see below).

## What I ran here (CPU + build + syntax only)

- **CUDA build of the changed targets**, fresh: the four objects of the changed TUs removed
  (`ling_model.cu.o`, `ling_kernels.cu.o` into `ling_engine`; `ling_main.cu.o` into `saguaro-ling`;
  `ling_host.cu.o` into `ling_model`), then `nice -n 10 ninja -j6 ling_engine saguaro-ling ling_model` in
  `scratch/build-cuda` (configured with `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`,
  `SAGUARO_HOST_LING=ON`, per the report's configure): **rc 0, 0 errors, 0 warnings** in the rebuilt objects
  (`scratch/review-cuda-build.log`). These three targets are exactly the ones the change touches: the changed
  `.cu` compile into `ling_engine`, and the changed headers are included by `ling_main.cu` and `ling_host.cu`,
  both recompiled clean here. The full `saguaro-model` host executable is left to the integration's full build,
  as the report says.
- **HIP `-fsyntax-only`, gfx1201** (ROCm clang from `/data/llm/toolchains/rocm-7.1-syntax`, ggml from
  `/data/llm/toolchains/llama.cpp-3cf03257` - the configure in `scratch/hip-syntax/configure` verified to
  carry both and `CMAKE_HIP_ARCHITECTURES=gfx1201`), through the tool's own `entry_command` transform on the
  `compile_commands.json` entries of exactly the two changed files: `src/ling/ling_model.cu` **OK**,
  `src/ling/ling_kernels.cu` **OK** (`scratch/review-hip-check.log`). The tool's full sweep was not run (the
  integration runs it once). Files with no HIP part: `config/env_reads_allow.txt` and `serve/env_switches.py`
  (config / generated table, not compiled); `ling_model.hpp` / `ling_kernels.cuh` are headers with no
  standalone compile, checked transitively through the two `.cu` TUs above (and `ling_main.cu` / `ling_host.cu`
  compile clean under CUDA here).
- **The repo's checks for the new setting** (RULES 12-28): `python3 tools/check_env_ban.py` rc 0 (3206 reads,
  all in the allowlist); `python3 tools/gen_env_switch_table.py --check` rc 0.
- **`tools/review_lint.py`**: OK (run after this file was written; see the commit).

**Test modules the plan names:** the plan names none, so none were run. The report's account is correct that
the family's CPU tests cannot exercise the doorbell (it needs mapped pinned memory published by a device
kernel), and the repo checks above are the ones RULES binds for a new setting.

## Left to the manager (GPU - never run here)

- The three ordered card runs of report §5: (a) base with `SAGUARO_LING_STEP_PROFILE=1`, (b) `SAGUARO_LING_DOORBELL=1`
  with the profile, (c) `SAGUARO_LING_DOORBELL=2` with the profile - (c) clean is the byte-identity gate, (b) vs
  (a) is the `wait` measurement.
- The family's GPU test modules, unset and with `SAGUARO_LING_DOORBELL=1`: `ling_unit_test`,
  `ling_capture_test`, `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`,
  `ling_mv_heads_test`, `ling_yarn_test`, `ling_gu_clamp_test` (report §5).
- The RULES 12-28 keep-or-drop call on the REPORT commit (nit 2), and the two card-sized open questions the
  report flags (the 60 s deadline; the P40's win).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 12-28 and D-069
checked instead.