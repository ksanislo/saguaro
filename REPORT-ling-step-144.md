# REPORT-ling-step-144: Ling's step on the model host against saguaro-ling

Measured 12-28 on an RX 9070 XT (16 GB, 8-core CPU, Ling-3.2-air Maya-S, 65536 context, one chat, drafts off,
GPU_MAX_HW_QUEUES=8, greedy, the same prompts): saguaro-ling 70-77 tok/s (13.3 ms a step), the model host 58-60
(16.8 ms).  A 29.6K read: 15.4 and 14.7 s (old) against 16.6 and 16.2 s (host).  On a Tesla P40 the host is the
faster one (27 against 38 ms).  Logs: ref/o_hw8.log (old), ref/q_hw8.log (host).

## The verdict

The host's +3.5 ms a step on the 9070 XT is not the engine's compute.  The router, the CPU lane, the fetch and the
waits are the same `LingModel` code in both programs (`src/ling/ling_model.cu`'s `step`).  What the host adds is a
roughly fixed per-step cost wrapped around that one engine call: `bind_row`'s book, the shared-tier expert-fetch
path, a second stream drain (found and fixed here), and the loop's picks/keep/book.  Being roughly fixed, it only
binds when the card's compute is fast - on the P40, where the GPU work dominates, the host is the faster program
(27 against 38 ms) and the overhead hides behind the card.

Three things come of it:

1. **A dev switch**, `SAGUARO_LING_STEP_PROFILE=1` (OFF by default, one line at the load says it is on), prints the
   ms per part for both programs, so the manager measures both once on the card and the 3.5 ms stands accounted
   for.  What each line carries is below.
2. **One gratuitous cost found and fixed (F1):** `copy_logits` waited on a `cudaStreamSynchronize` per cell, and
   every caller synced right after with its own `host_sync()` - the step paid two full drains where one stands.
3. **The read's 6-8 % has a structural cause:** the host pins the engine's MoE macro-block at P=1024 (the load
   line `pf=1024/1024`) because its plan books one chunk's rows; the old main grows it to 16384 (`pf=1024/16384`).
   A 29.6K read is then ~29 macro-blocks on the host against ~2 on the old main, each re-planning the experts and
   re-staging the cold ones.  The fix needs the host's plan to book more rows; it is proposed below and not done
   here, because it needs a card to size the workspace and to measure.

## Step 1 - one token through both (the decode table)

Per step, and per MoE layer where it says so.  "Engine" is `LingModel::step`, the same code in both programs.

| # | aspect | saguaro-ling (old main, 13.3 ms) | model host (16.8 ms) | where the host's extra sits |
|---|--------|----------------------------------|----------------------|-----------------------------|
| 1 | the engine step: router, CPU lane, fetch, wait, other | `LingModel::step` | `LingModel::step` - the same code | none in the engine itself; the engine's profile line is comparable across the two |
| 2 | expert weights for the CPU lane (per MoE layer, per token) | read `l.host_blobs` in place - per-layer pinned, `sys::alloc_nohuge` / `MADV_NOHUGEPAGE` | `tier_->acquire`: a lock-free `RamStore::find` per expert, then `blobp.assign(n_expert)` (and `gpv/upv/dpv` under lane parity) filled per layer per token - `src/ling/ling_model.cu:3759-3777` | the host's `cpu_lane` part runs the tier path, the old main's the in-place path; the profiler shows the difference |
| 3 | background VRAM promotion of the cold experts | fires (`l.host_blobs != nullptr`) | never fires - the block requires `l.host_blobs`, null in host mode (`src/ling/ling_model.cu`'s promo decision) | the host re-fetches cold experts from the RAM store more often; no prefetch, no promotion |
| 4 | binding the state | none - the step runs direct | `bind_row`: `layer_states` + the `HostState` vectors + `host_bind` + `host_mrope` (`models/ling/ling_host.cu`'s `run`) | the family's `bind=` part |
| 5 | the logits to the host | `sample_one`: the argmax kernel on the card + a 4 B D2H | `copy_logits`: the whole logits row (~628 KB) D2D into the window, then the picker reads the window (`models/ling/ling_host.cu:719`) | the family's `copy=` part; the host moves the whole row, the old main moves 4 bytes |
| 6 | stream syncs per step | 1 (the argmax D2H) | was 2 - `copy_logits`' per-cell sync **plus** `host_sync()`; 1 after F1 | F1 removed the redundant per-cell sync |
| 7 | the state sync | the D2H's sync | `host_sync()`: `cudaStreamSynchronize` on every card's `gp.s` (`src/ling/ling_model.cu:3255`) | the family's `sync=` part |
| 8 | the sampler | `sample_one` -> `argmax_logits` (a device kernel + 4 B D2H) | the device `WindowPicker` in `finish_group` - the picks run on the card (`runtime/sched/src/host_loop.cpp:2044`) | both on the card; the host's `picks=` part |
| 9 | per-token book | `conv_bind` + `emit_token` | `begin_group` + `store_.ensure_cells` + `finish_group`'s picks/keep + the loop's own book | the loop's `loop=` part |
| 10 | the K/V growth check | a cut every 16384 (`SAGUARO_LING_READ_PIECE` when nconv>1) | `store_.ensure_cells`, a bounds check per group | comparable |
| 11 | the wire frame per token | `emit_token` (the conv store + the wire) | `emit()` in `finish_group` (the conv store + the wire) | comparable |
| 12 | the expert residency accounting | `RAM=13640 (29.00 GiB)`, `SSD=0` | `RAM=0`, `SSD=13400 (18.98 GiB)` - the 29 GiB shared RAM store is counted under the drive's tier | the plan's question, answered below |

On row 12 - the plan asked whether the host's shared RAM store is counted as the drive's tier, and whether the step
then takes another path for those experts.  The load line counts it under the drive (`RAM=0`, `SSD=13400`), but the
step does **not** read it through the drive: `run_cpu_entries`' host branch reads the store's copies **in place**
through the tier (`tier_->acquire` returns the in-place pointers; `src/ling/ling_model.cu:3748-3772`, and its own
comment at 3749-3751: "the old host_blobs path read them in place too").  The path is lock-free (no lock), but it
is a lookup per expert plus the `blobp` fill per layer per token (row 2), and - row 3 - the host promotes nothing
to VRAM in the background.  Those, not a drive read, are the host's expert-side cost.

## Step 2 - the changes

### F1 - the redundant per-cell sync (fixed)

`models/ling/ling_host.cu`'s `copy_logits` enqueued the logits copy and then waited on it
(`cudaStreamSynchronize`) - per cell.  Every caller synced again right after: `run()`'s `host_sync()`,
`run_shared()`'s `engine_->host_sync()`.  So one token's step drained the stream twice where one drain stands.

The fix: `copy_logits` now only enqueues (it still checks the enqueue's own error), and the caller's single
`host_sync()` lands the copies and the state's writes together.  `run_shared` now does all the copies first, then
the one sync (`models/ling/ling_host.cu:410-418`).  This is safe: `host_sync()` synchronizes every card's `gp.s`,
which includes the `output_stream()` the copies were enqueued on (`src/ling/ling_model.cu:3255-3260`,
`ling_model.hpp:160`), and nothing reads the logits between the copy and that sync.  A transfer fault still
surfaces, at the caller's sync, as any CUDA error does.  On the measured one-chat step (R=1, W=1) this removes one
`cudaStreamSynchronize` a step; on a shared step of R rows it removes R of them.

### The dev switch - `SAGUARO_LING_STEP_PROFILE=1`

OFF by default.  Read once at the engine's load (`src/ling/ling_model.cu:1220`); one line at the load says it is
on.  Off, neither profiler reads the clock - each pays the one bool test where a read would be - so a normal run's
cost is a bool test per mark and per step.  On, it prints, per step:

- **the engine's line** (both programs - `StepProfiler` in `src/ling/ling_model.cu`):
  `ling step-profile: step router=.. cpu_lane=.. fetch=.. wait=.. other=.. total=.. ms` - the engine's half.
  `router` the gemv + grouped top-k; `cpu_lane` the CPU experts' compute and their H2D; `fetch` the expert
  machinery outside the lane (resolve, staging, the VRAM hits' GEMMs, promotions); `wait` the route pack's D2H and
  the fault check; `other` the wall less those four (attention, the dense layers, the norms, the head, launch
  overhead).  The multi-row forward (`step_rows`, R>1) is not split into the parts - its whole cost reads as
  `other`; the measured case (drafts off, W=1) goes through `step()`, whose parts are marked.
- **the old main's program line** (`src/ling/ling_main.cu`):
  `ling step-profile(program): sample=.. host=.. ms (engine .., step ..)` - `sample` is `sample_one`, `host` is
  `emit_token`, `engine` the engine's total, `step` the `model.step()` call.
- **the host's family line** (`models/ling/ling_host.cu`):
  `ling step-profile(family): bind=.. step=.. copy=.. sync=.. ms (R rows x W)` - `bind_row`'s book, the engine
  call, the logits copy's enqueue, the state sync; and `keep=` on its own line when a step keeps something (a
  width-1 step keeps nothing).
- **the host's loop line** (`runtime/sched/src/host_loop.cpp:2141`):
  `[host] step-profile: verify=.. picks=.. keep=.. loop=.. every=.. ms (R rows x W)` - the model's begin/finish,
  the device picker's picks, the family's keep, the loop's own book, and `every`, the step's whole cost.

The plan's six parts map onto these: **router, CPU lane, fetch, wait** are the engine's line (both programs);
**sample** is the old main's `sample=` and the host's `picks=`; **host** is the old main's `host=` (emit) and the
host's family `bind/copy/sync` plus the loop's `verify/keep/loop`.  One token's cost then stands in three lines on
the host (engine, family, loop) and two on the old main (engine, program), and the manager reads the host's extra
off the family and loop lines against the old main's program line.

## Step 3 - the read (the prompt path table)

Both read in chunks of 1024.  The differences:

| # | aspect | saguaro-ling (old main, 15.4/14.7 s) | model host (16.6/16.2 s) | cost |
|---|--------|--------------------------------------|--------------------------|------|
| 1 | the MoE macro-block `prefill_block_` | grows from the VRAM pool to 16384 - the load line `pf=1024/16384` (`src/ling/ling_model.cu:2211-2227`) | pinned at P=1024 - `pf=1024/1024`, because `host_state` forces `derived = P` (`src/ling/ling_model.cu:2209-2210`) | the host's: ~29 macro-blocks against ~2 over a 29.6K read, each re-planning the experts and re-staging the cold ones |
| 2 | where the read's experts live | per-layer pinned `host_blobs`, `RAM=13640`, `SSD=0` | the shared RAM store, counted `RAM=0`, `SSD=13400`; read in place through the tier | the host's: the tier lookup per expert (as decode row 2) |
| 3 | the read's turn rules | a cut every 16384 | "a read call of about 1000 ms' tokens, then decoding of its own time" (`SAGUARO_LING_READ_TURN_MS`) | comparable; the host interleaves reads and answers by turn |

The root cause is row 1.  The host forces `prefill_block_ = P` because "the host's plan books a chunk's rows"
(`src/ling/ling_model.cu:2209`): the host's plan (`work_bytes` / `host_plan`, `models/ling/ling_spec.hpp`) reserves
the step workspace for exactly one chunk's rows, so a larger macro-block would overrun what is booked.  The old
main, with no such booking, lets the macro-block grow with the VRAM pool.  Over a long read that is the difference
between ~2 expert-planning rounds and ~29.

**The proposal, not done here.**  Let the host's plan book more rows per chunk so `prefill_block_` can grow as the
old main's - either a larger `work_bytes`/`host_plan` booking in `models/ling/ling_spec.hpp`, or a larger read
chunk with the macro-block following it.  This needs a card to size the workspace against the pool and to measure
the read against it, so it is left to the manager rather than guessed at unattended.  The dev switch above does
not cover the read (it profiles the decode step); confirming this needs a read-side profile or the manager's
timings with a raised `prefill_block_`.

## The exact card commands

The switch is an env var; prepend it to the same commands that produced ref/o_hw8.log and ref/q_hw8.log.  It
prints to stderr, one line per step (plus the load line); capture stderr and read the parts off.

```sh
# the old main (saguaro-ling) - the command that produced ref/o_hw8.log, with the switch:
SAGUARO_LING_STEP_PROFILE=1 <the saguaro-ling serve/generate command> 2> old-profile.log

# the model host (saguaro-model, SAGUARO_HOST_LING=ON) - the command that produced ref/q_hw8.log, with the switch:
SAGUARO_LING_STEP_PROFILE=1 <the saguaro-model serve/generate command> 2> host-profile.log
```

To rebuild both on the card (CUDA; the same configure this run used):

```sh
cmake -S . -B scratch/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON
ninja -C scratch/build-cuda saguaro-ling saguaro-model
```

Read the host's extra off `host-profile.log`'s family and loop lines (`bind/copy/sync`, `verify/picks/keep/loop`)
against `old-profile.log`'s program line (`sample/host`); the engine's line should be near-equal in the two, and
whatever is not is the host's wrapper.  For the read, raise `prefill_block_` per the proposal above and re-time.

## Tests

Run here (CPU, build, syntax - no card):

- **CUDA build**, the touched targets, 0 errors: `ling_engine`, `saguaro-ling`, `ling_model`, `saguaro_host`,
  `saguaro-model` (the host executable that links them).
- **HIP `-fsyntax-only`** through ROCm's clang (gfx1201), on exactly the three changed `.cu` files:
  `src/ling/ling_model.cu`, `src/ling/ling_main.cu`, `models/ling/ling_host.cu` - all OK.  (`host_loop.cpp`,
  `host_main.cpp`, `host_loop.hpp`, `ling_model.hpp` are host C++/headers with no HIP part; the config and the
  generated switch table are not compiled.)
- **The family's card-free CPU tests**, one at a time: `ling_spec_test` (191 checks), `ling_expert_tier_test`
  (342), `ling_draft_test` (46), `ling_rows_test` (21), `ling_mrope_test` (ok), `ling_tower_test` (14) - all
  pass.  `ling_tower_test` links the family adapter (`ling_host.cu`) this branch changes, so it also confirms the
  adapter and `LingTower::place()` still stand.
- **The repo's checks:** `tools/check_env_ban.py` (3205 reads, all in the allowlist), `tools/test_settings_doc.py`
  (5 tests OK), `serve/test_legacy_env_warn.py` (18 tests OK, run with the venv interpreter that carries jinja2).

Left to the manager (a card):

- **The GPU tests** the family has, which need a card: `ling_kernels_test`, `ling_mixed_gu_test`,
  `ling_mv_heads_parity_test`, `ling_unit_test`, `ling_mv_heads_test`, `ling_capture_test`, `ling_yarn_test`,
  `ling_gu_clamp_test`.
- **The card measurement** of both programs with `SAGUARO_LING_STEP_PROFILE=1`, and the read-side confirmation of
  the `prefill_block_` proposal.

The changes are additive - a profiler that is off by default, and F1's removal of a redundant sync - so they do not
touch the engine's compute path beyond taking out the second drain; the GPU tests confirm the engine on the card.