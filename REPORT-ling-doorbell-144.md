# REPORT-ling-doorbell-144: Ling's step hands its routes to the CPU without a second GPU queue

Ported QFN's expert doorbell to Ling's step, behind `SAGUARO_LING_DOORBELL` (off until measured).  The step's
route pack and the CPU lane's `cur` now land from the compute stream's own kernel into mapped pinned host
memory, and the CPU polls the ring - so no second stream (and no second hardware queue) sits between two
layers of a step.  CPU + CUDA build + HIP syntax only; the cards serve other work, so every card run is left to
the manager and listed below.

Two commits on `saguaro/q1-ling-doorbell-144` (base `903d99abfc`):

- `d06f45773e` - the publish kernel (`src/ling/ling_kernels.cu`, `.cuh`): `route_db_publish` /
  `route_db_publish_win`, additive and unused on its own.
- `36d8ce87ae` - the port behind the switch (`src/ling/ling_model.cu`, `.hpp`), the check mode, the wait
  comparability, and the env plumbing (`config/env_reads_allow.txt`, `serve/env_switches.py`).

Plan step 1 (read the reference and quote it) produced no file change - the quotes are in §1 below; there was
nothing to commit for it.  Plan steps 2, 3 and 4 are one implementation (the port *is* the switch-gated code,
and the wait comparability is part of it), so steps 3 and 4 ride in the porting commit rather than being
split out; the split that is made is kernel (step 2's piece) vs. wiring + switch (steps 3+4).

**This REPORT's commit vs ref/RULES.md 12-28** ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never
committed into the branch's tree"): the task's explicit instruction is to commit it, and the branch's standing
pattern (the prior review's `827fdf2141`, flagged there as "the manager's") commits the report with a
named-path `git add -f` past the shared exclude (`/data/llm/maya/.git/info/exclude` ignores
`REPORT-ling-doorbell-144.md`).  The branch's current tree tracks no REPORT/PLAN file - ancestor `d504593dc1`
added `REPORT-ling-step-144.md`, which is no longer in the tree - so RULES 12-28 is otherwise in force.  This
commit follows the explicit instruction and the standing pattern; whether the report stays in the tree or is
dropped to satisfy RULES 12-28 is the manager's call, flagged here rather than decided silently.

## 1. The reference (QFN), quoted - what the port copies, for CUDA and for HIP

QFN's step tells the host thread from INSIDE the compute stream: a kernel writes the layer's routing into
pinned host memory and then rings a sequence number; the host thread polls it.  The pieces, with file:line:

- **The mapped pinned regions** - `engines/qfn/src/core/layer.cpp:4676-4680` (`doorbell_init`): one region per
  field, each `cudaHostAlloc(..., cudaHostAllocMapped)` then `cudaHostGetDevicePointer`, "so the device and the
  host have different pointers to the same bytes and no copy is needed to publish them".  **CUDA flags:**
  `cudaHostAllocMapped` (QFN) / `cudaHostAllocMapped | cudaHostAllocPortable` (this port, matching Ling's own
  mapped tp buffers at `src/ling/ling_model.cu:2810-2812`).  **HIP flags:** `hipHostAllocMapped` - the same
  mapped-pinned flag under the compat header; QFN's own HIP test allocates with `hipHostMallocMapped`
  (`engines/qfn/tests/hip/handoff.cpp:15-20`).  Ling's port uses the CUDA spelling (`cudaHostAllocMapped`),
  which the HIP compat header maps to the HIP one (the same route Ling's tp buffers already take).
- **The publish kernel** - `engines/qfn/src/kernels/cuda/elementwise.cu:317-333` (`doorbell_publish_kernel`):
  the payload's stores, then `__threadfence_system()`, then `__syncthreads()`, then thread 0 rings the sequence
  with a **volatile** store.  **The ring is an in-memory increment, not a stored literal**
  (`elementwise.cu:188-191`): a value passed in is evaluated on the host at capture time, so a captured graph
  would ring the same number on every replay.  **The fence is not decoration** (`elementwise.cu:192-204`):
  without it the host observes the ring and then reads a payload that has not landed.
- **The HIP fences** - `elementwise.cu:206-215` (`doorbell_ring_kernel`) and `329-331` (the publish kernel's
  HIP branch): on RDNA4 (gfx1201) a plain *or volatile* store to mapped pinned memory stays in the card's L2
  until the stream is synchronized, so **HIP fences a second time after the ring** (`#if defined(__HIPCC__)
  __threadfence_system(); #endif`, `#697`; `tests/hip/handoff: 0 of 100 rings seen without a sync; volatile, a
  system-scope atomic store or a fence after the store: 100 of 100`).  CUDA does not need the second fence.
- **The host poll** - `engines/qfn/src/core/session.cpp:1156-1198` (`session_loop`): the ring is read through a
  **volatile** pointer (a cached host line would never see the device's write), and each spin iteration makes
  one driver call (`cudaEventQuery` on a probe event) - `session.cpp:1168-1175`: on the QFN driver the
  device's write to mapped pinned memory becomes host-visible only when the driver is entered.  A stream that
  ends without the ring is a fault (`session.cpp:1193-1198`).  On HIP a pure memory spin works given the
  fence + volatile (`tests/hip/handoff.cpp:77-80, 109-112`), but the port keeps the reference's driver query so
  one shape is right on both drivers.
- **Why the second queue is the problem** - `runtime/mem/include/saguaro/mem/gpu_queues.hpp:1-6`: a step's
  graph can wait on the card for the host thread, so what the host thread waits for beside one must not lie
  behind it on the same hardware queue.  The measured wait (ref/9070xt-profile.txt: every layer's 96-byte
  `h_route_pack` and the 10 KB `gp.cur` on `gp.s_d2h`, each waiting on an event of `gp.s`) is exactly the
  hand-off that costs a queue switch when the two streams' queues share a pipe of the card.

The port copies all of this: mapped pinned regions (CUDA `cudaHostAllocMapped|Portable`, HIP
`hipHostAllocMapped` via the compat header), one publish kernel per layer that writes the pack + `cur` and
rings with an in-memory increment fenced before and (HIP) after, and a host poll that reads the ring volatile,
makes the per-iteration driver query, and never spins for ever.

## 2. What changed (the port)

**`src/ling/ling_kernels.cu` / `.cuh`** - `route_db_publish_kernel` + the `route_db_publish` /
`route_db_publish_win` wrappers.  ONE kernel on the compute stream's own queue writes the layer's route pack
words and the CPU lane's `cur` rows into the mapped pinned regions, `__threadfence_system()`, `__syncthreads()`,
then thread 0 increments the mapped sequence (volatile; HIP fences again after).  `route_db_publish` is the
single-row `RoutePack` (96 B); `route_db_publish_win` is `step_rows`' per-row `RoutePackWin`s (one ring for all
rows' packs).

**`src/ling/ling_model.cu` / `.hpp`** -

- `Model::doorbell_` read once at the load (`SAGUARO_LING_DOORBELL`); one line at the load says it is on
  (ref/RULES.md).  `0`/off (default): the `s_d2h` hand-off exactly as before.  `1`: the doorbell.  `2`: the
  check - both hand-offs run and their bytes are compared.
- Per-Gpu mapped pinned regions (`h_db_seq`/`d_db_seq`, `h_route_pack_db`, `h_route_win_db`, `h_cur_db` + their
  device pointers) and the probe event `ev_db`, allocated only when the switch is on, freed in `~Model`.
- `Model::doorbell_wait(gp, il)` - the CPU's poll (QFN `session_loop`'s shape): volatile ring read, the
  per-iteration `cudaEventQuery` driver call, and no spin for ever - a stream that ends without the ring, a
  stop (`host_stop_`), or a 60 s deadline ends the wait (the same property the old `cudaEventSynchronize` had
  through the stall watchdog: `runtime/sched/src/host_loop.cpp`'s `Watchdog`, `src/ling/ling_main.cu`'s
  `g_wd_busy`).  The ring count is a wrap-safe signed difference.
- `ffn_moe_decode` (the single-row step) and `ffn_moe_decode_win` (`step_rows` / the window path): with the
  switch on, the `s_d2h` `cur` copy and the pack D2H are replaced by one publish kernel + probe record on the
  compute stream; the lane reads the doorbell's `cur`/pack.  **No other queue sits between two layers of a
  step.**  `s_copy` keeps the uploads (the lane's H2D, the promotions).  Check mode (`2`) also runs the `s_d2h`
  copies and `memcmp`s both hand-offs, throwing on any difference.
- **`SAGUARO_LING_STEP_PROFILE`'s `wait` stays comparable** (plan step 4): the `wait` ProfMark now wraps the
  event sync (off) or the CPU's poll of the ring (on) - the same landing, read from mapped pinned memory
  instead of a stream copy, so the manager reads the two side by side.

**`config/env_reads_allow.txt`** - the new read `src/ling/ling_model.cu  SAGUARO_LING_DOORBELL` (sorted).
**`serve/env_switches.py`** - regenerated (`tools/gen_env_switch_table.py`; one line added).

The change is additive and off by default: with `SAGUARO_LING_DOORBELL` unset the step runs the `s_d2h` hand-off
exactly as before, so output is bit-identical to the base.  With the switch on, the same bytes reach the CPU
(either by the stream copy or by the kernel's mapped write) - check mode (`2`) proves it per layer.

## 3. Files with no HIP part

- `config/env_reads_allow.txt`, `serve/env_switches.py` - config / generated switch table, not compiled.
- `src/ling/ling_model.hpp`, `src/ling/ling_kernels.cuh` - headers; no standalone HIP compile.  Their changes
  are additive (new `Gpu` fields, a new method declaration, two new kernel declarations) and are checked
  transitively through the two `.cu` translation units that include them (below).  `src/ling/ling_main.cu` and
  `models/ling/ling_host.cu` also include `ling_model.hpp` but are NOT changed by this branch; they are left to
  the integration's full HIP sweep (which also rebuilds them), and the header's additions cannot break them.

## 4. Tests run and their results (CPU + build + syntax only; no card)

- **CUDA build** (the touched targets), `nice -n 10 ninja -j6`, rc 0, **0 errors**: `ling_engine` (compiles the
  changed `ling_model.cu` + `ling_kernels.cu` - both objects built clean), `saguaro-ling` (links; `ling_main.cu`
  includes the changed header), `ling_model` (the model host's family; `ling_host.cu` includes the changed
  header).  These three are exactly the targets the change touches: the changed `.cu` compile into `ling_engine`,
  and the changed headers are included by `ling_main.cu` (saguaro-ling) and `ling_host.cu` (ling_model).  The
  full `saguaro-model` host executable is NOT built here - its target pulls in ~107 objects mostly unrelated to
  this change (the QFN MMQ template instances, the other families), past "only the targets the change touches";
  it links the `ling_model` family built here, and the integration's full build covers it (the task: "the
  integration runs that once").  Configure: `cmake -S . -B scratch/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=OFF`.  The only warnings are the pre-existing `exl3.cu` set, none in
  a changed file.
- **HIP `-fsyntax-only`** (ROCm clang, gfx1201), on exactly the two changed `.cu` files, through the commands in
  the configure's `compile_commands.json` (the tool's own `entry_command` transform), **both OK**:
  `src/ling/ling_model.cu`, `src/ling/ling_kernels.cu`.  The configure was run once with
  `tools/hip_syntax_check.py`'s own `prepare` + `run_configure` (driven from `scratch/hip_configure_only.py`)
  and its full 668-file sweep stopped, per the task - the integration runs that once.
- **The repo's checks** (ref/RULES.md 12-28, for a new `SAGUARO_*` read), all pass:
  - `python3 tools/check_env_ban.py` - 3206 reads, all in the allowlist (rc 0).
  - `python3 tools/gen_env_switch_table.py --check` - rc 0 (the table is current).
  - `tools/test_settings_doc.py` - 5 tests OK (the new read is engine-side, not a serve/saguaro.py read, so it
    needs no `docs/SETTINGS.md` row; the test confirms the checked list is unaffected).
  - `serve/test_legacy_env_warn.py` - 18 tests OK (run with the venv interpreter that carries jinja2).

**Test modules the plan names:** the plan (`PLAN-ling-doorbell-144.md`) names no test module, so none of the
family's test modules were run here.  None of them could exercise the doorbell anyway: it needs a card (mapped
pinned memory published by a device kernel), and the family's CPU tests (`ling_spec_test`,
`ling_expert_tier_test`, `ling_draft_test`, `ling_rows_test`, `ling_mrope_test`, `ling_tower_test`) cover the
planner / tier / draft / window / mrope / tower, not the step's hand-off.  The repo checks above are the ones
the binding RULES name for a new setting.

## 5. Left to the manager (a card) - the exact commands

The switch is an env var; prepend it to the same serve/generate commands that produced `ref/o_hw8.log` (old
main, saguaro-ling) and `ref/q_hw8.log` (model host, `SAGUARO_HOST_LING=ON`).  It prints to stderr (one load
line; with the profile, one line per step).  Capture stderr and read the parts off.

Rebuild both on the card (CUDA; the configure this run used):

```sh
cmake -S . -B scratch/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON
ninja -C scratch/build-cuda saguaro-ling saguaro-model
```

The three runs to make, each with the step profile on so `wait` is comparable:

```sh
# (a) the base, unchanged - the s_d2h hand-off (SAGUARO_LING_DOORBELL unset):
SAGUARO_LING_STEP_PROFILE=1 <the saguaro-ling / saguaro-model serve-generate command> 2> doorbell-off.log

# (b) the doorbell on - measure `wait` against (a):
SAGUARO_LING_DOORBELL=1 SAGUARO_LING_STEP_PROFILE=1 <same command> 2> doorbell-on.log

# (c) the check - both hand-offs run and are compared per layer; a mismatch throws, so a clean run proves the
#     doorbell's bytes equal the stream copy's:
SAGUARO_LING_DOORBELL=2 SAGUARO_LING_STEP_PROFILE=1 <same command> 2> doorbell-check.log
```

What a card run must show:

1. **(c) clean** - the check mode throws `ling doorbell: the check mode's two hand-offs differ (layer N)` on any
   mismatch; a full decode (and a `step_rows` / multi-row run, if the seat is on) completing without that throw
   is the byte-identity proof.  This is the correctness gate; run it first.
2. **(b) vs (a)** - the engine's `wait=` part (and the host's `sync=`/loop `every=`) lower with the doorbell on
   than off, on the 9070 XT where the queue-switch cost was measured (ref/9070xt-profile.txt: `wait` 10.5-20.4
   ms a step).  The `router` / `cpu_lane` / `fetch` / `other` parts should be near-equal between the two; what
   moves is `wait`.
3. The load line `ling doorbell: on (SAGUARO_LING_DOORBELL=...)` appears exactly when the switch is set.

The family's **GPU tests**, which need a card and confirm the engine end to end (the doorbell touches the step,
so the unit / capture / kernel tests are the ones that would catch a regression): `ling_unit_test`,
`ling_capture_test`, `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`, `ling_mv_heads_test`,
`ling_yarn_test`, `ling_gu_clamp_test`.  With `SAGUARO_LING_DOORBELL=1` set for these, the engine runs the
doorbell path; the default (unset) run confirms the base is untouched.

## 6. Open questions

- **The 60 s deadline** in `doorbell_wait` is a guess (no card to size it): a healthy step's `wait` is
  single-digit ms, so 60 s is generous, but it is the one number here that a card measurement would confirm or
  tighten.  A dead card is already caught sooner by the stream ending without the ring and by the host loop's /
  old main's stall watchdog; the deadline is the third net.
- **Whether the doorbell is faster on the P40** (sm_61, no `__nanosleep`, and where the GPU work dominates):
  the plan's motivation is the 9070 XT's queue switches.  On the P40 the old `cudaEventSynchronize` may already
  hide behind the card (ref/REPORT-ling-step-144.md found the host faster there), so the doorbell's win there
  is unmeasured - the manager's card run decides whether to enable it on that target or leave it off.
- **`route_db_publish`'s single block of 256 threads** copies the pack (96 B / `nrow` x 384 B) and `cur`
  (10 KB / `W` x 10 KB) with a strided loop.  That is QFN's shape (its publish kernel is also `<<<1, 1024>>>`);
  whether a wider launch or a `float4` copy is faster for the 10 KB `cur` is a card measurement, not taken here
  (the win, if any, is small beside the queue switch the doorbell removes).
- **Check mode's cost** - mode `2` runs both hand-offs and a `memcmp`, so it is a verification mode, not a
  measurement mode; it is never on by default and the profile's `wait` is only comparable in modes `0` and `1`.