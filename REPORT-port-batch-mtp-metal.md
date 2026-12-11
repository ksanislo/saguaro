# REPORT - port-batch-mtp-metal

Task: `PLAN-port-batch-mtp-metal.md` - Mac batch slots draft MTP proposals (PolyStrata #578 `da1ce90a` + #651
`06b531c6`, merged). Base `saguaro/q1-rel-136-rc5` (v1.3.6-rc5, `3e72339715`).

Four commits, named paths, no attribution lines:

| commit | what |
| --- | --- |
| `0139d5816c` | the draft layer's K/V is the slots', one set each, so a batch slot can draft |
| `03083c94f2` | a batch window's slot takes more than one row, folded per slot |
| `f1f534f448` | the gate is lifted, the draft round is synchronous |
| `d4583e2c5b` | NOTICE.md credit + one CHANGELOG line under 1.3.6 |

`git diff --stat 3e72339715..HEAD`: 8 files, +286 / -104.

## What was wrong

`--batch-mtp` was refused on Metal at `engines/qfn/src/program/generate.cpp:6650`:

```cpp
const char* why = on_mac ? "the Mac build's batch slots draft nothing (one row a slot a window)" : ...
```

Three things had to be true before that refusal could come out, and none of them were:

1. **The draft layer's K/V was one global set.** `MtpDrafter::mtp_kv_` was a single `const QsaState*`. With two
   batch slots drafting, both would write the same K/V cells - the second slot's drafts would read the first
   slot's keys.
2. **A window's slot took exactly one row.** `Window::run_rows` refused `n != 1` per group. A slot given drafts
   needs `1 + give[t]` rows (`window_plan.hpp`'s layout), and each slot's accepted prefix has to be folded into
   its own GDN state - not the group's.
3. **`draft_launch` / `draft_poll` were stubs that failed the round.** The pipelined slot groups call
   `draft_launch()` then `draft_poll()` (`generate.cpp:18265`, `:18284`); on Metal those returned
   `"mtp: the Mac's batch slots do not draft"`, so lifting the gate alone would have failed every round.

## What changed

### 1. Per-slot draft K/V (`0139d5816c`)

`engines/qfn/metal/src/engine/window.cpp`, `engines/qfn/src/core/mtp.cpp`:

- `mtp_kv_` (one global) -> `std::vector<const strata::core::QsaState*> mtp_kv_of_`, size `kMaxSlots`. New
  `mtp_slot_of(st)` resolves a state to its slot index; `mtp_kv_bind(sts)` re-binds the window to the slots'
  sets; `slot_ix_of(x)` is the inverse.
- The per-slot draft scratch (`mkq_`, `mvq_`, `mksc_`, `mvsc_`, `mtail_`, `mdead_`, `mpooled_`) is now
  `kMaxSlots` entries, allocated in `mtp_load`. `kv_resize` resizes the *current* slot's set; `kv_cell_bytes`
  counts registered states; `vram_parts` counts only the slots that draft.
- `mtp_encode(..., int erow = 0, int step = 0, int kvslot = 0)`: `step` indexes `mqids_` rows, `kvslot` indexes
  the K/V set. Bounds guards added.
- `mtp_prefill` / `mtp_draft` take `const strata::core::QsaState* kv` first, resolve the slot, switch `s_`, and
  read the slot's own `R_` rows via the new `Slot::mtp_row0` (set per group in `run_rows`, `0` alone, reset in
  `run()`).
- `mtp_kv_register` collects into `std::vector g_mtp_kv` and re-binds when `g_window != nullptr`;
  `mtp_load_pending` calls `w->mtp_kv_bind(g_mtp_kv)`.
- `reset()` zeroes the current slot's `mtail_` / `mdead_`.
- `mtp.cpp` call sites pass `&st_` (`mtp_prefill` ~`:1763`, `mtp_draft` ~`:2130`).

### 2. Per-slot rows and folds (`03083c94f2`)

`engines/qfn/metal/src/engine/window.cpp`, `engines/qfn/src/core/verify.cpp`:

- `struct Grp { Slot* s; int row0, n; int64_t pos0; int bix = -1; }`. `run_rows` sets `bix = b` and no longer
  refuses `n != 1` - it only refuses `n != 1` when `partial_` is on (the `SAGUARO_METAL_PARTIAL` diagnostic,
  which is documented as refusing multi-row groups; that refusal is kept, not guessed at).
- `fold(ds, n_keep, hp, int64_t row0 = 0)` - the fold reads `ghist[hp]` and writes `ghist[1-hp]` at `row0`. All
  five call sites updated (`encode` ~`:1345`, `checkpoint_save`, `commit` eager, prompt path ~`:2894` passes
  `partial_ ? 1 : 0`).
- `Slot` gains `pend_fold_hp = -1` and `fold_row0 = 0`. `flush_fold` uses `pend_fold_hp >= 0 ? pend_fold_hp :
  1 - hp` and flips `hp` only for the batch convention. `checkpoint_save` now calls `flush_fold(s_)`. `reset()`
  and `checkpoint_restore()` clear both new fields. `commit()`'s lazy branch sets `pend_fold_hp = -1` and
  `fold_row0 = partial_ ? 1 : 0`.
- `run_rows` end: `n == 1` groups flip `hp`; `n > 1` groups record `fold_row0` / `pend_fold_hp` only - the fold
  *length* comes from the verdict, which is not known until the window has run.
- New `commit_rows(const int* keep, std::string& err)`: `keep[bix]` is the accepted prefix per slot (`nullptr`
  = all rows kept). PLE history is updated for the kept rows only; `pend_fold = n`, `fold_row0`, `pend_fold_hp`
  are set for `n > 1` groups.
- C API `window_commit_rows(void* w, const int* keep, std::string& err)`; `verify.cpp`'s declaration updated.
- `verify.cpp` Metal `batch_launch_rows`: no longer refuses `defer`; runs the window and commits only when
  `!defer`. New Metal branch at the top of `Verifier::commit_deferred`:
  `if (!last_batch_) return true; window_commit_rows(metal_, keep, err); last_batch_ = false;`.

The fold semantics follow `engines/qfn/metal/kernels/gdn.metal`'s `GdnArgs.commit`: `0` verify (no write to
state/hist), `1` commit after the last token, `0x100 | k` commit after the first `k` tokens in place. `layer_g`'s
`cmk` is `gs.size()==1 ? cm : G.n==1 ? 1u : !partial_ ? 0u : win_head_ ? (0x100u|1u) : 1u`.

### 3. The gate and the draft round (`f1f534f448`)

`engines/qfn/src/program/generate.cpp`, `engines/qfn/src/core/mtp.cpp`, `engines/qfn/include/strata/core/mtp.hpp`,
`engines/qfn/include/strata/program/batch_gate.hpp`:

- The `#if defined(SAGUARO_GPU_METAL) ... on_mac = true ...` refusal is gone. The Mac now runs the same gate as
  CUDA and HIP: `--batch 2` or more, `--mtp`, `--spec 2` or more, each stage on its own GPU, `--serve`.
- `batch_gate.hpp`'s header comment said Metal refuses `--batch-mtp`; it now says the slots draft.
  `kMetalMaxSlots` (3) is unchanged - the window's slots beside the main conversation's.
- Metal `draft_launch` / `draft_poll` are implemented. The Mac's draft is one synchronous round - the window reads
  the slot's own rows in place, its own K/V - so the launch does the work and the poll reports it done, holding
  the drafts and their probabilities between the two in new `live_tok_` / `live_prob_` members. A round longer
  than the caller asked for is truncated; the cells past it are overwritten by the next round, as `draft()`'s own
  rows are. `ms_draft` / `rounds` are not double-counted (`draft()` already updates them).

## What differs from the source

PolyStrata #578 and #651 target a **separate tree** (`engine/src/poly/`) and touch **no `.metal` files** - their
"Metal half" is the same C++ engine compiled against Metal, not Metal kernels. This port extends **our** window
engine (`engines/qfn/metal/`), so almost nothing is a copy:

- **No kernel changes.** `msl/mtp_chain.metal` and `msl/mtp.metal` are untouched. The plan named
  `msl/mtp_chain.metal` as something to port; it did not need porting - our draft kernels already take the slot's
  rows and K/V, they were just never given a batch slot's rows.
- **The fold is ours.** PolyStrata's `engine.cpp` folds per sequence in its own `step()`; our window folds in
  `window.cpp`'s `fold()` / `flush_fold()` against `ghist`, with the `GdnArgs.commit` convention above. The
  per-slot `pend_fold_hp` / `fold_row0` pair is new here.
- **`commit_rows` is new.** PolyStrata commits per sequence inside its loop; our window commits once for the
  whole group, so the accepted prefix has to arrive per slot (`keep[bix]`).
- **The draft round is synchronous.** PolyStrata's Metal path is also synchronous, but our pipelined slot groups
  ask for `draft_launch` / `draft_poll`; rather than add a second stream we made the launch do the work. This is
  a deliberate simplification, not a port.
- **#651's decode-only auto-gating is NOT ported.** It adds `BatchMtpMode::kAuto` with `batch_mtp_max_seqs` and
  `batch_mtp_min_hit` (`scratch/pr651.diff:291-307`). The max-seqs half already maps onto what we have
  (`kMetalMaxSlots = 3`, `plan_limits.mtp_active_max`); the hit-rate half does **not** - it gates on a
  `chain_rule_` that `generate.cpp` sets only for the *solo* drafter (`:15679`, `:29793`), never for `slot_mtp`.
  Our batch slots gate on `min_p` and `plan_limits` alone. Adding a hit-rate rule to batch slots would be new
  work, not a port, so it is left out and noted here.
- **Naming.** `SAGUARO_*` throughout; no `STRATA_*` or `POLY_*` names introduced.

## Verified here (Linux, no GPU)

This host is Linux (`mangonel`, Debian 13), **not** a Mac. `engines/qfn/metal/CMakeLists.txt` has
`if(NOT APPLE) message(FATAL_ERROR "metal/ builds on macOS only")`, so the Metal engine cannot be built or run
here. What was checked:

- **Metal host sources** through `scratch/metal-syntax/check.sh` (flags copied from `strata_metal_kernels` in
  `engines/qfn/metal/CMakeLists.txt`, plus hand-written macOS header stubs in `scratch/metal-syntax/stub/`):
  `window.cpp`, `verify.cpp`, `mtp.cpp` all check clean. `mtp.cpp` only without
  `-DSAGUARO_NATIVE_EXPERTS=1` (that pulls in `ggml.h`; there is no llama.cpp checkout at `third_party/llama.cpp`).
- **CUDA**: `nvcc -std=c++20 -x cu -fsyntax-only` on `mtp.cpp`, `verify.cpp`, `generate.cpp` - all clean.
- **`tools/check_non_linux.py`**: passes, "30 of 31 source(s) checked ... 1 skipped" (`mtp.cpp`, same `ggml.h`
  reason).
- **HIP**: no ROCm on this host (`/opt/rocm*` absent), so `tools/hip_syntax_check.py` could not run. The changed
  shared files (`mtp.cpp`, `verify.cpp`, `generate.cpp`, `mtp.hpp`, `batch_gate.hpp`) are backend-neutral C++
  apart from the `#if defined(SAGUARO_GPU_METAL)` arms, but the HIP check is owed.

**Nothing here proves the Metal engine runs.** No build, no test, no token. The correctness of the per-slot fold,
the `commit_rows` prefix handling and the synchronous draft round is unverified until the card test below.

## The card test (the manager's)

Build the Metal engine on the Mac and run, with a Qwen4-35B-A3B GGUF that has an MTP graft:

```
# 1. drafting off - the reference
saguaro generate --model <qwen4-35b-a3b> --mtp <mtp.gguf> --spec 4 --batch 2 --serve ...   # no --batch-mtp

# 2. drafting on
saguaro generate --model <qwen4-35b-a3b> --mtp <mtp.gguf> --spec 4 --batch 2 --serve --batch-mtp ...
```

Greedy (`--temp 0`). **The tokens must be identical between 1 and 2** - that is the plan's bar ("tokens must equal
drafting off (greedy)"). Then:

- **Acceptance**: the engine's `--batch-mtp` report line should show 90-100 % acceptance (PolyStrata's numbers for
  two slots). Below that, the fold or the K/V binding is wrong.
- **Exactness**: PolyStrata reports two slots exact 48/48. Ours should match at `--batch 2`.
- **Speed**: M5 Ultra +27.8..+38.8 % is their figure; ours will differ (our draft round is synchronous, theirs is
  not necessarily), but it should be positive.
- **Three slots**: `--batch 3` is the `kMetalMaxSlots` cap. `--batch 4` must be refused with "the Mac build runs
  at most 3 conversations at once".
- **The diagnostic**: with `SAGUARO_METAL_PARTIAL=1` and `--batch 2`, multi-row groups are refused (documented,
  not guessed at). Confirm the refusal is clean and the message says so.
- **Restore**: a saved chat restored into a batch slot (`--batch 2`) must produce the same tokens as a fresh one -
  `checkpoint_save` / `checkpoint_restore` now call `flush_fold(s_)` and clear `pend_fold_hp` / `fold_row0`.

If the tokens diverge, the first places to look are: `Slot::mtp_row0` (is the slot reading its own group in
`R_`?), `mtp_kv_of_` / `mtp_kv_bind` (is each slot writing its own K/V set?), and `commit_rows`' `keep[bix]`
(is the accepted prefix per slot the one the verdict produced?).

## Not done / owed

- The Mac build and the card test above.
- The HIP syntax check.
- `mtp.cpp` with `-DSAGUARO_NATIVE_EXPERTS=1` (needs a llama.cpp checkout).
- #651's hit-rate auto-gating for batch slots (new work, not a port - see above).