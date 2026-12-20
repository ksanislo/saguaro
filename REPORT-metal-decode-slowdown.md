# REPORT: metal-decode-slowdown - why 1.4 decodes ~15 % slower than 1.3.13 on Metal

Branch `saguaro/q1-metal-decode-slowdown` off `saguaro/q1-int-14n` (= 1.4.0-beta.13, 0bc232cfc).
Plan: `PLAN-metal-decode-slowdown.md`. Evidence base: `ref/mac-notes-1220.md` (M2 Max, Qwen4 UD-Q4_K_XL,
parallel 2; beta.12 decode 31.0 vs v1.3.13 36.8 tok/s, -15.6 %, 2K -3.8 %, 8K -5.5 %, noisy rounds
17.1/30.3/40.2, one 2-at-once run collapsed 21.0 -> 4.8 total). No GPU and no Mac were used here:
everything below is code reading, git-history diffing and CPU-only / syntax checks.

## Headline

The decode slowdown's top cause is the **MU-2/MU-3 expert-arena give/regrow churn**: the pressure
monitor wears the streamed expert arena down (the Mac's own soak measured it giving back 18 slots and
growing back 4, against beta.10's 8/1), the arena stays short, decode runs at the expert-miss rate, and
each decode step then waits synchronously on expert reads from the mapped model file. This base carries
the mechanism but **not** the fix: the fix already exists on the sibling branch `saguaro/q1-mac-mu-fixes`
(its live 12-20 bisection ties the same wear-down to 31.6 vs the base's 46.6-47.0 tok/s), which the
mac-notes name ("the arena churn is exactly what mu-fixes addresses; fix = q1-mac-mu-fixes +
mu5-samplers") and which is **not merged into int-14n / beta.13**. This run adds the cheapest decisive
A/B switch so ONE Mac run confirms the cause, and documents the fix for the manager to merge.

## What changed (step 2, committed bfa6c3048)

A switch-gated A/B env switch, `SAGUARO_METAL_UNIFIED_DRAIN`, that takes the MU-2 unified drain off so
one Mac run can tell the arena's give/regrow apart from every other decode-step change.

| file | change |
|---|---|
| `engines/qfn/src/program/generate.cpp` | `unified_drain_on` env read (default ON); `SAGUARO_METAL_UNIFIED_DRAIN=0` leaves the Mac sampler unset (the monitor posts no `Where::unified` asks) and skips the drain's creation (`foreign_unified_tick` returns at its null check). +23/-4. |
| `config/env_reads_allow.txt` | the new `(generate.cpp, SAGUARO_METAL_UNIFIED_DRAIN)` pair. |
| `serve/env_switches.py` | regenerated (`gen_env_switch_table.py`), +1 switch. |

Behaviour: default ON (unset or nonzero) is 1.4's behaviour unchanged and byte-identical on the on path
(`if (true) { block }` === `{ block }`). OFF is the **pre-MU-2 state** - the monitor's `Samplers::mac`
left unset, the feature-OFF shape the MU-3 review describes (by default only the tests set it) - not
1.3.13's `pressure_tick`; restoring that stopgap is mu-fixes' job, not this switch's. The switch is a
diagnostic, so production behaviour does not change unless the Mac sets it.

## Step 1 - the decode-step diff, suspects and likely per-token cost on Metal

`src/metal` (the GLM engine) is byte-identical between v1.3.13 and this base (same tree hash). Every
Metal change is in `engines/qfn/metal` and the shared `engines/qfn/src` + `runtime/mem`. Ranked:

1. **MU-2/MU-3 arena give/regrow - TOP suspect, real per-token cost.**
   The monitor (MU-3's Mac sampler, `mac_sample_pressure`) posts a 1.5 GB give ask on every macOS warn;
   `foreign_unified_tick` (park_tick's pace, between windows) drains them through `UnifiedGiveDrain` ->
   `Broker::external_pressure` -> `ExpertStream::give_way`, which **munmaps each chunk's tail**
   (`stream.cpp:893`). The CLEAR regrows **once** (`Broker::regrow`, no retry); `grow_back`'s hinted
   `mmap` **gives up silently** when the munmap'd hole was taken by another mapping
   (`stream.cpp:925-929`); revived slots come back **empty** (`lru_back`, `stream.cpp:936`, no refill).
   Net: gives far outnumber regrows, the arena sits short, and a decode step's MoE layers miss in the
   arena and **wait synchronously** for the expert read from the mapped model file
   (`stream.cpp:699-708`, `done_cv_.wait` over every missed slot; misses read on the I/O threads,
   `read_part`). Per-token cost: each step's wait stretches with the miss rate - the mac-notes' steady
   -15.6 % plus the noisy rounds (17.1-40.2) are this; the mu-fixes bisection measured 31.6 vs
   46.6-47.0 tok/s for the same mechanism. **This base has the mechanism and none of the fix**
   (7e4a622d4 / f7d35f5eb / b842bf3ca / c9b38336a are all absent - verified by `git merge-base`).
2. **MU-1 ledger recording - negligible per-token.** Every Metal allocation is booked in the process
   Ledger under a mutex (`mtl_ledger.hpp`). Cost is per-allocation, and decode makes no per-token
   allocations (K/V resize is stepwise). The mincore-settle-on-the-serve-thread stall (570-680 ms every
   2 s) is mu-fixes' fe2fab45f/02c47b34f and is **not in this base** - so it is not this slowdown's cause.
3. **Metal host sampler (mu5 / dbbaabd54) - zero for the greedy bench.** Sampled/penalised/biased
   requests now pick on the host, but `slot_row_redraw` (`host_sampler.hpp:271`) keeps the window's
   (GPU) pick for an unbiased unpenalised greedy row - byte-for-byte the old path. The bench is greedy.
4. **Per-step host work (penalties / logit_bias / priority reads) - zero for the greedy bench.**
   Unpenalised greedy takes a null penalty buffer and the byte-for-byte path (`generate.cpp:11492`);
   `logit_bias` is set at admission, not per token; `SAGUARO_PRIORITY_READS` defaults off.
5. **P4 unit split of the decode loop - zero.** The P4 units are verbatim moves (refactor); behaviour
   unchanged (the unit commits' verbatim checks).
6. **Command-buffer count / waits per step, new sync/readback per token - none.** The `stream.cpp` /
   `mtl_rt.mm` diffs are only the MU-1 Owner-parameter tagging; the drain runs between windows, never
   inside a step; no new per-token sync or readback.

## Step 2 - what the Mac should run (the A/B)

Goal: one alternated run tells the arena give/regrow apart from everything else. If decode recovers to
the v1.3.13 figure with the switch 0 and sits at the beta figure with it 1, the MU-2 drain is confirmed.

- **Test copy:** this branch built in the Mac's beta test folder (`build-metal/qfn/saguaro-qfn`), pointed
  at the Qwen4 UD-Q4_K_XL config (the mu-fixes REPORT's "Option B" config-copy pattern works without
  touching saguaro-beta). Build is a manager/Mac step (no Apple SDK here).
- **Commands (alternated to control for the daytime noise, as the mac-notes did):**
  1. `SAGUARO_METAL_UNIFIED_DRAIN=` (unset, = 1.4 behaviour) `./saguaro.sh --bench --bench-rounds 2` on
     the Qwen4 config; record the decode median.
  2. `SAGUARO_METAL_UNIFIED_DRAIN=0 ./saguaro.sh --bench --bench-rounds 2` (drain off, arena keeps its
     fill); record the decode median.
  3. Alternate 1/2 a third time. For the several-at-once case, the same alternation with
     `--bench-parallel` at the config's 2 places.
- **Log lines to read (engine stderr):**
  - Switch ON: `mem.unified_give{want=...,freed=...}`, `mem.unified_clear{...}`, "the expert arena gave
    back N slots ... the arena is N GB now", "the expert arena grew back". The arena size should drop and
    the gave-back count should run far ahead of the grew-back count (the soak's 18/4).
  - Switch OFF: those lines should be **absent** (the monitor posts no unified asks); the arena stays at
    its fill for the whole run.
  - The decode tok/s is the verdict: OFF near 36.8 (v1.3.13) with ON near 31.0 confirms the cause.
- **If confirmed:** the fix is mu-fixes (below); merge it and re-run the mu-fixes acceptance
  (`p3-scenarios.sh mu1-reconcile`, `arena-regrow`) - its final build's steady-state decode recovered to
  within 1 % of the base (46.6-47.3 vs 46.6-47.0 tok/s; the first two runs pay the load and the arena's
  fill) and arena-regrow PASSed on its setup.

## Step 3 - the 2-at-once collapse

What can stall a conversation on Metal for seconds in the batch / give-way path:

- **The decode step's synchronous wait on expert misses is the stall.** `stream.cpp:699-708` blocks the
  serve thread (`done_cv_.wait`) until every expert a step missed is read in from the mapped model file
  on the I/O threads. One conversation at the miss rate is a steady slowdown; **two conversations
  thrash a shrunken arena** - both working sets compete for the (now smaller) arena and for the file
  cache / mmap'd model pages - so the miss rate for both approaches 100 %, the read-ahead
  (`ahead`, `stream.cpp:592`) can no longer keep the predicted experts resident, and each step's wait on
  file reads (with page faults once pressure evicts the mapped pages) stretches towards seconds. That is
  the 21.0 -> 4.8 total shape: both answers collapse together, not one stalling while the other runs.
- **The give-way path amplifies it and is safe from GPU races but not from the wear-down.** `give_way`
  runs at park_tick's pace between windows (never inside a step), so it does not unmap a slot mid-read;
  but it munmaps chunk tails whose holes other mappings (a K/V growth, a capture - and with two
  conversations there are twice as many in flight) then take, so `grow_back` fails silently more often
  and the arena cannot recover. Revived slots are empty, so even a successful regrow leaves decode at the
  miss rate (mu-fixes measured 20.0 vs 41.1 tok/s for empty revived slots).
- **Synchronous K/V growth adds serve-thread stalls in this base.** The mem-thread K/V copy growth
  (mu-fixes' b599b6377, `kv_grow.hpp`) is **not** here, so a growing conversation's K/V copy blocks the
  serve thread; with two conversations growing, that is more serve-thread time off decode.
- **Caveat:** the mac-notes' 4x collapse was one run and "can't separate from noise". The mechanism is
  real and is the same arena wear-down as the steady slowdown, amplified 2x; a quiet-night rerun (the
  mac offered one) would confirm whether the 4x figure reproduces. Conversation saves are **not** the
  stall - 1.4 moved the save writes off the request path (issue #16).

## Step 4 - the fix

The cause is clear (the MU-2 arena wear-down). The **complete, verified fix already exists** on
`saguaro/q1-mac-mu-fixes` (off int-14l), not merged into this base:

| commit | what |
|---|---|
| 7e4a622d4 | MU-2: drain coalescing, the armed + retried regrow, idle K/V yield, in-place arena regrow (PROT_NONE MAP_FIXED reservations so `grow_back` cannot fail into a taken hole), and refill of the revived slots |
| f7d35f5eb | the queued gives run as one give of their SUM (not the largest ask) |
| b842bf3ca | a warn that outlasts macOS's lag gives again (`insist`); the CLEAR comes after the hold whatever its room |
| c9b38336a | coalesce by need (repeats of one need give their largest; distinct needs add) |
| 02c47b34f / 7f5382634 | MU-1 ledger report off the serve thread; footprint-mode probe; drift race |
| b599b6377 | the decoding slot's K/V copy growth on the mem thread (`kv_grow.hpp`) |

I did **not** backport any of it onto this branch, deliberately:
- The fix's mechanism half is in `stream.cpp` (Metal, PROT_NONE reservations + `refill_locked`), which
  cannot be built or run here and is the part that makes the regrow actually work; the pure
  `unified_drain.hpp` half (armed/retried regrow) alone is incomplete without it.
- It is the manager's fix branch (the mac-notes name it as the fix), and a partial duplicate here would
  conflict with the eventual merge and ship an incomplete change.
- The plan's step 4 is conditional on a cause that is "clear **and safe**"; this one is clear but its
  safe, complete form is mu-fixes, so the right move is to confirm with the step-2 A/B and merge mu-fixes.

The step-2 switch is the safe, reversible, verifiable contribution: it confirms the cause on the Mac in
one run and does not change production behaviour.

## Tests run and results (CPU-only / syntax; no GPU, no engine)

| check | result |
|---|---|
| `tools/check_env_ban.py` | rc 0 - 3133 reads, all in the allowlist (2282 pairs) |
| `tools/gen_env_switch_table.py --check` | rc 0 after regenerating `serve/env_switches.py` (+1 switch) |
| `generate.cpp` `-fsyntax-only` (SAGUARO_GPU_METAL=1, the Metal arm) | rc 0, 0 errors (under a scratch `sys/sysctl.h` stub - the macOS header this Linux host lacks; check_non_linux's documented generate.cpp SKIP) |
| `tools/hip_syntax_check.py --arch gfx1201 -j 16` | rc 0 - src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201 |

No ctest module was run: the plan names none, and the switch lives in generate.cpp's serve wiring (not a
CPU-testable unit); its real verification is the on-Mac A/B run. The `__APPLE__` `fps.mac` arm is a
one-line `if` prefix on the existing assignment with `unified_drain_on` in the scope the `-fsyntax-only`
run verified; its real check is the Mac build.

## Open questions for the manager

1. Does the step-2 A/B (switch 0 vs 1) recover the decode speed on the Mac? The decisive confirmation.
2. Is the 2-at-once 4x collapse reproducible on a quiet night, or was it noise?
3. Does mu-fixes (merged) fully recover the speed and the collapse? (Its own runs: steady-state within
   1 % of the base, 46.6-47.3 tok/s, arena-regrow PASS - but on its setup, not this Mac's beta config.)
4. The greedy divergence from token 11 on Metal: the sibling `p40-beta-divergence` job works the CUDA
   side. Is the Metal divergence the same MU-2/MU-3 churn (a give/regrow landing mid-answer changes the
   arena state) or separate? Out of scope here; flagged so the two jobs' findings are shared, not duplicated.
5. `SAGUARO_METAL_UNIFIED_DRAIN` is a diagnostic env switch (CFG-2 would put a real setting in
   settings.toml). If it stays past this investigation, decide whether it graduates to a setting or is
   removed once mu-fixes lands.

## GPU / Mac tests owed to the manager (none run here)

1. The full Metal build (`build-metal/qfn`) of this branch - the `__APPLE__` `fps.mac` arm and the seams.
2. The on-Mac A/B run (step 2 above): `SAGUARO_METAL_UNIFIED_DRAIN` 0 vs 1, alternated, `--bench` and
   `--bench-parallel`, reading the `mem.unified_*` / arena-size lines and the decode medians.
3. If mu-fixes is merged: its acceptance (`p3-scenarios.sh mu1-reconcile`, `arena-regrow`) and a re-soak.
4. The 2-at-once collapse night rerun (the mac offered one).