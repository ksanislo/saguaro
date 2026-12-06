# REVIEW-RESULT - bl4 (MiniMax-M3.1 saved conversations with the DSpark drafter loaded)

Verdict: **FIX-FIRST** - one HIGH finding breaks the brief's "behaviour with the feature OFF must be
unchanged" requirement on the default configuration (a run that loaded DSpark - the default where the
pack has one - with `SAGUARO_MM3_SLOT_DIR` unset): the new valid-run clamp in `Draft::propose` fires
for every conversation shorter than the drafter's window and narrows the draft's attention window, so
draft tokens and DSpark acceptance change run-to-run even when no save/restore ever happens. Output
tokens are unaffected (the target verifies every draft), but the plan's card batch measures acceptance
against an un-restarted baseline that this change itself alters. One MEDIUM (latent VRAM corruption on
a cross-window restore) and nits below. The four commits otherwise follow the plan (one commit per
step, REPORT/PLAN uncommitted, deviations disclosed with reasons), the section's file/park layout is
byte-consistent between `state_save` and the park image, and both named CPU test modules pass at HEAD.

Diff reviewed: `1bf3eb873..HEAD` (cadf31d95 / db7ff47a4 / 2a25fb6da / 323dca1db), 9 files, +445/-34,
against `PLAN-bl4-mm3-saves-dspark.md` and `REPORT-bl4-mm3-saves-dspark.md`.

## Findings by severity

### HIGH - the propose() window clamp fires in the ordinary case: feature-OFF behaviour changes

`src/mm3/mm3_dspark.cu:437-447`. The clamp:

```cpp
int w = g.window;
if (fill_from > P)
    w = 0;
else {
    const long long room = (long long) P - fill_from + 1;
    if (room < (long long) w) w = (int) room;
}
```

In an ordinary run the first context feed (`context_finish`, `src/mm3/mm3_dspark.cu:409-417`, called
for every solo forward via `src/mm3/mm3_model.cu:4836-4838` - `rows` is empty solo, `--parallel` turns
the drafter off) sets `fill_from = 0`. For a conversation of `P < window - 1` positions (window = 4096
by default, `src/mm3/mm3_dspark.cu:276`), `room = P + 1 < window`, so `w` is truncated to `P + 1`.
`draft_block` then sets `lo[t] = max(0, P + t - w + 1) = t` (`src/mm3/mm3_kernels.cu:2969`) instead of
the base's `lo[t] = 0` (base passes `g.window` unconditionally - verified at `1bf3eb873`,
`src/mm3/mm3_dspark.cu:394` there), and `window_attn` reads `[t, P+B-1]` instead of `[0, P+B-1]`
(`src/mm3/mm3_kernels.cu:1758`): draft row t drops its first t written, valid context rows. With
block = 7 that is up to 6 rows for every draft block of every conversation under ~4K positions -
i.e. nearly all conversations - on runs that never save or restore. The clamp is only needed when
`fill_from > 0` (a restore placed rows at a nonzero start) or the run is empty (reset); with
`fill_from = 0` the kernel's own `max(0, ...)` already keeps every read at or above the run's start,
so any `w <= window` is safe. Fix: clamp only when `fill_from > 0` (keep `w = g.window` when
`fill_from <= 0`; keep `w = 0` when `fill_from > P` - the empty-run case is sound: both attention
kernels emit 0 on an empty key range, `src/mm3/mm3_kernels.cu:1820` and `:1244-1258`). Consequences
are acceptance and speed, not correctness (target-verified), but this is precisely the "byte-identical
paths with the feature OFF" the brief checks, and it silently degrades draft quality (the whole point
of a 4K draft window) while confounding the plan's CARD BATCH acceptance comparison. No host test can
catch it (device code); after the fix the card batch's acceptance-vs-un-restarted arm becomes
meaningful again.

### MEDIUM - the section's geometry check omits `window`: a cross-window restore can write past the ring

`src/mm3/mm3_model.cu:5199-5207` validates the header with `dspark_header_ok` and compares `layers`
and `kv` against the reading run's `Draft::geo()`, but not `window`; `Draft::state_load`
(`src/mm3/mm3_dspark.cu:586-604`) re-checks the same two. The section's `rows` can then exceed the
reading run's ring: a file saved by a drafter pack with a larger `sliding_window`
(`g.window = pk.num("dspark.dflash.sliding_window", 4096)`, `src/mm3/mm3_dspark.cu:276`; the `.meta`
identity deliberately carries no drafter geometry - `state_id`, `src/mm3/mm3_model.cu:5000-5005`,
unchanged) restored on a run whose pack has a smaller window gives `m_use` up to the file's window,
while `ring_runs` (`src/mm3/mm3_dspark.cu:69-85`) assumes `m <= ring` ("a span wraps at most once",
ring = window + 64): its second run's `rows[1] = m_use - l1` can exceed `ring`, and the
`cudaMemcpyAsync`/`cudaMemcpy` at `src/mm3/mm3_dspark.cu:608-611` (load) then reads/writes past the
`kc`/`vc` ring allocation - device OOB, corruption or a stale-error failure, not the "reset the
window" posture the report promises for a mismatched pack (REPORT:113-115). Reachable only with two
different DSpark packs for the same target, so latent, but the fix is one term: add
`hs.window == dg.window` to the check at `src/mm3/mm3_model.cu:5200` (or clamp `m_use` to `ring` at
`src/mm3/mm3_dspark.cu:597`). Placement itself is position-correct for any ring size (`pos % ring`),
so a window check loses nothing.

### Nits / notes

- `Model::park_end` (`src/mm3/mm3_model.cu:5486-5489`) clears `plans` but not `dhdr`/`dsegs`/
  `dsec_dst`; the job is dead in between (`live` false) and the next `park_begin` resets all three
  (`src/mm3/mm3_model.cu:5287-5288`), and `park_begin`'s `bail` lambda clears only `plans` too - no
  bug, noted for symmetry.
- The save/restore alignment relies on `fill_to == n - 1` at save time (the section's rows are a
  suffix ending at the last position; `state_span`, `src/mm3/mm3_dspark.cu:537-547`, and the restore's
  `pos0 = file_rows - m_file`, `src/mm3/mm3_dspark.cu:591-597`). That holds in every reachable state:
  every solo forward feeds the drafter's context (`src/mm3/mm3_model.cu:4836-4838`), a gap or a
  backwards feed restarts the run (`src/mm3/mm3_dspark.cu:411-413`), and picture conversations are
  never saved. Worth a comment rather than a change.
- The clamp and the run bookkeeping are device-side and untested by the named modules (the host codec
  is pinned, `tests/mm3_state_gate_test.cpp:68-104`); the card batch is the only catcher - and per the
  HIGH finding it must be re-run after the fix for the acceptance arms to mean anything.
- The report's step-3 claim that the section read "sits inside `if (I.draftm)`" is verified
  (`src/mm3/mm3_model.cu:5189`): a file WITH a section on a run without the drafter is never read past
  the layers; an old file on a run with the drafter reads 0 bytes at EOF and resets (`:5197`).

## Checks that passed

- **Plan compliance**: four commits, one per step; REPORT/PLAN uncommitted (untracked; the plan's line
  29 honoured); the plan's two doc spots plus the `docs/DIVERGENCE.md` item-6 correction are present
  and match the new rule (`docs/SETTINGS.md:2109`, `docs/FEATURES.md:481`,
  `docs/DIVERGENCE.md:303-313`); the disclosed signature deviations (`state_load`'s `file_rows`/`hdr`,
  `state_bytes(n)`) and the `state_span` rows deviation are sound and explained; the park-carries-the-
  ring choice is justified (the pool path is the default save when there is room).
- **File/park layout consistency**: the park image is byte-identical to `state_save`'s output for the
  same n - per layer K rows, K scales (when nonzero), V rows, V scales, index keys
  (`src/mm3/mm3_model.cu:5370-5404` vs `:5051-5085`), then the section header + K's rows + V's per
  layer in position order (`park_state`, `src/mm3/mm3_dspark.cu:636-659`, vs `state_save`,
  `:548-580`); `park_bytes` adds the same `state_bytes(n)` the caller leases
  (`src/mm3/mm3_main.cpp:707-715`), `park_begin` re-checks `bytes >= park_bytes(n)`
  (`src/mm3/mm3_model.cu:5231-5234`), and `park_write` writes `j.bytes` (image + section). A parked
  conversation restores through `Model::state_load` with the section intact.
- **Locks/threads/stdout**: no new mutexes; the new state (`fill_from`/`fill_to`, `sbuf`) is touched
  only by the serve thread (context/propose/state_save/state_load/park_begin); `ParkJob`'s new fields
  are staged before `live.store(release)` and read after `live.load(acquire)` by the worker
  (`src/mm3/mm3_model.cu:5323`, `:5329`); the move constructor carries `dhdr`/`dsec_dst`/`dsegs`
  (`:565-566`); the draft's ring copies ride the head GPU's park stream behind the head's gate
  (`:5416-5441`; the draft runs on the head's serve stream - `src/mm3/mm3_model.cu:2666` - so the gate
  covers its writes), `done[head]` is re-recorded after them on the same FIFO stream and the wait loop
  (`:5445-5453`) covers every copy; no new stdout lines, so no interleaving.
- **Generated files**: `serve/qfn_engine.py` untouched (not in the diff); `src/mm3/mm3_main.cpp`
  untouched as the report claims, so the `serve/test_new_engines_ui.py:1022-1023` pin and the
  `env("MM3_SLOT_DIR")` occurrences hold.
- **Tests really exercise the change**: `tests/mm3_state_gate_test.cpp` pins the rule
  (`state_ok_rule(false)` / `!state_ok_rule(true)`), both notes, the target sizes, the header
  round-trip, `dspark_section_bytes` (header + layers*2*rows*kv*2, following the header's `rows`) and
  all `dspark_header_ok` refusals; re-run here at HEAD: `ctest -R "mm3_state_gate"` 1/1 Passed and
  `ctest -R "mm3_slots"` 1/1 Passed (after a fresh incremental rebuild of both targets, rc 0);
  `tools/check_hip_compat.py` exit 0 ("every CUDA name and header the HIP build compiles has a
  mapping, no inline PTX, and no void* arithmetic").
- **No paths outside the repo, no secrets**: the diff adds none (the `/opt/llm/var/...` example in
  `docs/SETTINGS.md` matches the file's existing style).

## GPU tests left to the manager (none run here - no CUDA/HIP binary, no engine, no nvidia-smi)

The plan's CARD BATCH (mangonel, MiniMax-M3.1-Flash-Maya-S solo with DSpark), after the HIGH fix:

1. A 20K conversation, restart, continue: the restore line appears, greedy tokens equal an
   un-restarted run, and the "DSpark kept X of Y" line (`src/mm3/mm3_main.cpp:1273`) within a few % of
   the un-restarted run - with the clamp fix in, this arm finally compares like with like.
2. An OLD file (no section) restores and drafts (window reset: weak drafts until `window` new
   positions, then normal).
3. The report's additions: a park-path restore (`SAGUARO_MM3_PARK_MB` on, eviction mid-run, read
   back) and a save after a restore (the short-run `state_span` rows path).
4. New with the fixes: a short-conversation (< 4096 positions) acceptance A/B before/after the clamp
   fix (the HIGH finding's direct measurement), and - if a second DSpark pack with a different
   `sliding_window` exists - the cross-window restore of the MEDIUM (expected: reset, not corruption).
5. The HIP build of `maya-mm3` on a ROCm host (the compat check passed, the compile was not run here).