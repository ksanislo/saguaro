# FIX-REPORT — port-batch-mtp-metal (review fixes)

Fixes for the `REVIEW-RESULT.md` findings on this branch. Each fix is its own commit. Everything
below was checked on this host with CPU-only tools; nothing that touches a GPU was run (the cards
serve other work). The GPU tests are listed at the end for the manager.

## HIGH — per-slot draft K/V is never bound; batch slots fall back to slot 0

**Changed** (commit `14829f6791`, `engines/qfn/metal/src/engine/window.cpp` +
`engines/qfn/src/core/mtp.cpp`).

The review is right, and I confirmed the mechanism: `mtp_kv_bind` resolved each registered K/V
state through `slot_of_kv`, which only sees a state lying inside some session's `qsa_states`
array (pointer arithmetic `st - x->ss->qsa_states` bounded by `x->kq.size()`). The registered
state is `MtpDrafter::st_` — a value member (`mtp.hpp:341`, registered at `mtp.cpp:355`), not an
element of any `qsa_states` array — so `slot_of_kv(&st_)` returned `nullptr`, `slot_ix_of`
returned `-1`, every drafter was dropped, `mtp_kv_of_` stayed all-`nullptr`, `mtp_slot_of`
returned `-1`, and `mtp_draft`/`mtp_prefill` kept `s_` on the window's current slot, which the
free-function wrappers force to slot 0. In a batch, every slot's drafts read and wrote slot 0's
MTP K/V and slot 0's `mtp_row0` rows — the exact bug the per-slot K/V was meant to fix.

The fix binds by drafter identity rather than by `qsa_states` membership, as the review suggested:

- `mtp_kv_register` now takes the owning session (`MtpDrafter::load` passes `&ss`, the session the
  drafter was carved from — the main conversation's for the solo drafter, `bslot_ss[0][b]` for
  batch slot b's).
- `mtp_kv_bind` resolves each state to the slot that holds that session (`slot_of(owner)`), so a
  batch slot's drafter binds to the slot beside the main one's instead of being dropped.
- The batch slots are added after the window first binds (`mtp_load_pending` runs at `window_init`,
  before `init_slots`/`add_slots`), so `add_slots` re-binds once those slots exist. A state whose
  session no slot holds is still dropped (its conversation left).

Alone / feature-OFF: the main drafter binds to slot 0 and `mtp_row0` is 0, so it reads and writes
the same buffers and rows as before — the solo path is unchanged.

Consequences of `mtp_kv_of_` now being populated (all read the same vector the bug left empty):

- `kv_cell_bytes` and `vram_parts` count the MTP K/V of the slots that draft (they counted zero in
  the broken case — see the `kv_cell_bytes` nit below).
- `window_kv_pools` returns the drafter's K/V pools again, so conversation snapshots of the
  drafter's K/V (`conversation_snapshot.cpp`) carry them instead of empty pools. This matches the
  pre-port behaviour, where `kv_pools` matched the drafter by `st == mtp_kv_`.

## MEDIUM — the report is committed, against the plan's explicit rule

**Changed** (commit `4808932e95`). `REPORT-port-batch-mtp-metal.md` (added by `181743c150`) is
untracked with `git rm --cached` and kept on disk uncommitted, as the plan intends ("never commit
REPORT/PLAN"). The merge no longer carries it. `PLAN-port-batch-mtp-metal.md`, `REVIEW-RESULT.md`
and `REVIEW-BRIEF.md` were already untracked working docs and are untouched.

## NIT — `commit_rows` bounds-checks `g.bix` against `MAXT`

**Changed** (commit `7407fad333`). `keep` is the host's accepted prefix per batch slot, one entry a
slot, and `g.bix` is the slot's index in `bslot_`, so the bound is now `bslot_.size()` instead of
`MAXT` (the window's row count). Safe today either way — `run_rows` only ever sets `bix`
`< bslot_.size()` — but the check now guards the array it indexes.

## NIT — `kv_cell_bytes` under-counts the MTP K/V when binding fails

**Not changed separately — resolved by the HIGH fix.** The under-count happened only because
`mtp_kv_of_` was all-`nullptr` in the broken case. With the binding fixed, `mtp_kv_of_` is
populated, so `kv_cell_bytes` (and `vram_parts`) count the MTP K/V of the slots that draft. I did
not switch it to count every allocated set (`mkq_.size()`): that would over-count the MTP K/V for
slots that do not draft, and `vram_parts` counts the bound sets the same way, so the bound count is
the accurate figure. The review's point stands — a robust count would have made the bug easier to
spot from logs — but the root cause is gone.

## NIT — no runtime test exercises the new batch path

**Not added here — a GPU test, left to the manager.** The batch acceptance test the review
recommends (≥2 slots, failing if all slots shared slot 0's K/V) needs a card to run drafts on
several slots; this host has none and the cards serve other work. The binding logic is only
CPU-checkable as far as a syntax check (done); a runtime test needs the window's GPU context. It is
listed under "GPU tests left to the manager" below.

## Checks run on this host (CPU-only, no GPU)

- `tools/check_non_linux.py` — 30 of 31 sources checked, 1 skipped (`core/mtp.cpp` includes
  `ggml.h` and no llama.cpp checkout was found), exit 0. Matches the review.
- `scratch/metal-syntax/check.sh engines/qfn/metal/src/engine/window.cpp` — `ok`
  (`-fsyntax-only`; nothing run, no GPU). The narrowing warnings it prints are pre-existing.
- `core/mtp.cpp`'s change (the `mtp_kv_register` declaration and its call) is inside
  `#if defined(SAGUARO_GPU_METAL)`, so the CUDA/HIP builds never see it; it is type-correct
  (the declaration matches the `window.cpp` definition; the call passes `&st_` and `&ss`). It could
  not be syntax-checked here for want of a ggml checkout — the same reason `check_non_linux.py`
  skips it.
- The CUDA/HIP syntax checks the plan names were not run: they need `nvcc`/ROCm outside this
  worktree (the review already found `nvcc -fsyntax-only` is not reproducible here) and a
  llama.cpp checkout, and this change does not touch a CUDA/HIP source.

## GPU tests left to the manager

1. **The port's card test** (PLAN): build on the Mac and run the two-chat A/B; tokens must equal
   drafting off (greedy).
2. **A batch (≥2 slots) acceptance test** (the review's recommendation, and the runtime evidence
   the HIGH fix needs): two or more conversations drafting at once, checking each slot's drafts
   read and write their own MTP K/V and `mtp_row0` rows. It would fail if every slot still shared
   slot 0's K/V. This cannot run on this host.