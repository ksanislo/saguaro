# FIX-REPORT - bl4: the REVIEW-RESULT.md findings fixed

Branch `saguaro/q1-bl4-mm3-saves-dspark`, on top of the review commit `812125885`. Verdict was FIX-FIRST:
one HIGH, one MEDIUM, four nits. Every finding is addressed below; two commits per finding are split so
each fix is one commit, as the review's fixes name them. Diff over `812125885`: 2 files, +27/-8
(`src/mm3/mm3_dspark.cu`, `src/mm3/mm3_model.cu`). No GPU was touched: the build and both test modules
are CPU-only; the GPU tests are listed for the manager at the end.

Fix commits:

- `254590807` dspark: the propose() window clamp fires only where a restore or a reset can leave rows unwritten (bl4 review HIGH)
- `490dd45b6` mm3: the dspark section's geometry check compares the window too (bl4 review MEDIUM)
- `36b61c04c` mm3: the park job's section fields torn down with the rest, and the span's suffix alignment noted (bl4 review nits)

## Finding by finding

### HIGH - the propose() window clamp fired in the ordinary case (feature-OFF behaviour changed) - FIXED

`254590807`, `src/mm3/mm3_dspark.cu:437-452`. The clamp now fires only where unwritten rows below the
window can actually exist: `fill_from > P` keeps `w = 0` (the empty-run case - `reset()`, or a restore
whose rows end before the request's tokens; sound, both attention kernels emit 0 on an empty key range,
`mm3_kernels.cu:1820` / `:1244-1258`), and the room clamp applies only when `fill_from > 0` (a restore
placed the run at a nonzero start - there the clamp keeps `lo[t]` at the run's first position, never
below it). A run from position 0 - every ordinary run, including every run that never saves or restores -
keeps `w = g.window`, exactly what the base passed unconditionally at `1bf3eb873`: `draft_block` sets
`lo[t] = 0` and `window_attn` reads `[0, P+B-1]` as before, so draft tokens and DSpark acceptance are
byte-identical to the base with `SAGUARO_MM3_SLOT_DIR` unset, and the plan's card-batch acceptance-vs-
un-restarted arms compare like with like again. The comment above the clamp now says why the three cases
split. No host test can catch the change (device code) - it is in the manager's list below (item 4).

### MEDIUM - the section's geometry check omitted `window` (cross-window restore could write past the ring) - FIXED

`490dd45b6`. `hs.window == (uint64_t) dg.window` added at `src/mm3/mm3_model.cu:5204` (the review's
first option): a file saved by a pack with a larger `sliding_window`, restored on a run whose pack has a
smaller one, now fails the check and takes the reset path - the "reset the window" posture REPORT:113-115
promises for a mismatched pack - instead of giving `state_load` an `m_use` past the ring (`ring_runs`
assumes `m <= ring`, so the second run's rows could read/write past the `kc`/`vc` allocation). The same
term also went into `Draft::state_load`'s own geometry re-check (`src/mm3/mm3_dspark.cu:597`, with the
window named in the error): that check exists precisely to refuse a header the draft's geometry does not
match (`mm3_dspark.hpp:105-106`), it already re-checks layers and kv for the same reason, and the Draft
is a public class - the model-level check alone would leave the API's contract one term short. The
review's alternative (clamping `m_use` to `ring` at `mm3_dspark.cu:608`) was not taken: placement is
position-correct for any ring size (`pos % ring`), so a window check loses nothing and matches the
mismatched-pack posture.

### Nit - `park_end` / `bail` left `dsegs`/`dsec_dst` stale - FIXED (the cheap part)

`36b61c04c`, `src/mm3/mm3_model.cu:5495-5497` (`park_end`) and `:5306-5307` (the `bail` lambda): both
now clear `dsegs` and null `dsec_dst`, before `live.store(false)` in `park_end`'s case (the slot still
reads free only once wholly empty). No bug either way (the job is dead in between, `park_begin` resets
both), done for the symmetry the review noted. `dhdr` deliberately left: `park_begin` does not clear it
on any path either (its no-drafter path nulls `dsec_dst`/clears `dsegs` at `:5290-5291` and lets
`park_state` overwrite `dhdr`), so clearing it only at teardown would be asymmetric with the planning
side, and stale header bytes are never read - the worker reads `dhdr` only after `live` acquire, and
every `park_begin` stages it before the release.

### Nit - the save/restore suffix alignment relies on `fill_to == n - 1` - FIXED (as a comment, per the review)

`36b61c04c`, `src/mm3/mm3_dspark.cu:541-545`: `state_span`'s comment now records that the span ends at
the last position because `fill_to == n - 1` in every reachable state (every solo forward feeds the
drafter's context, a gap or a backwards feed restarts the run, picture conversations are never saved) -
which is what the restore's `pos0 = file_rows - m_file` relies on. No code change, as the review said.

### Nit - the clamp and the run bookkeeping are device-side, untested by the named modules - NOTED, no change

Correct as written: the host codec is pinned (`tests/mm3_state_gate_test.cpp:68-104`) and nothing on the
host can observe `propose`'s window. The card batch is the only catcher, so it is re-listed for the
manager below (item 4 is its direct measurement, and every GPU item must run against these three fixes,
not the reviewed HEAD).

### Nit - the report's step-3 claim verified - NO ACTION

The review verified it (`src/mm3/mm3_model.cu:5189`: a file with a section on a run without the drafter
is never read past the layers; an old file on a run with the drafter reads 0 bytes at EOF and resets).
Nothing to change.

## Verification (CPU only)

- Build: incremental CUDA build of `maya-mm3` + `mm3_state_gate_test` + `mm3_slots_test` in
  `scratch/build-bl4` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 13.1, `nice -n 19`, the plan's
  targets only) - built clean (only the pre-existing `mm3_os.hpp` volatile-remark warnings).
- `ctest -R "mm3_state_gate"`: 1/1 Passed. `ctest -R "mm3_slots"`: 1/1 Passed (one at a time, per the
  run rules). Neither test's sources changed - the fixes are in the engine's `.cu` files - so both stay
  green by construction and were re-run to confirm.
- `tools/check_hip_compat.py`: exit 0 ("every CUDA name and header the HIP build compiles has a mapping,
  no inline PTX, and no void* arithmetic"; the one SyntaxWarning is the tool's own, pre-existing).
- `serve/qfn_engine.py` and `src/mm3/mm3_main.cpp` untouched; no new stdout; no paths outside the repo.

## GPU tests left to the manager (none run here - no CUDA/HIP binary, no engine, no nvidia-smi)

All against `36b61c04c` (the three fixes), on mangonel, MiniMax-M3.1-Flash-Maya-S solo with DSpark:

1. The plan's CARD BATCH: a 20K conversation, restart, continue - the restore line appears, greedy
   tokens equal an un-restarted run, and the "DSpark kept X of Y" line (`src/mm3/mm3_main.cpp:1273`)
   within a few % of the un-restarted run. With the HIGH fix in, the acceptance arms finally compare
   like with like.
2. An OLD file (no section) restores and drafts: window reset - weak drafts until `window` new
   positions, then normal.
3. The report's additions: a park-path restore (`SAGUARO_MM3_PARK_MB` on, eviction mid-run, read back)
   and a save after a restore (the short-run `state_span` rows path).
4. The HIGH finding's direct measurement: a short-conversation (< 4096 positions) acceptance A/B before
   vs after the clamp fix (`254590807`) - acceptance should move toward the un-restarted baseline's.
5. The MEDIUM's measurement, if a second DSpark pack with a different `sliding_window` exists for the
   same target: the cross-window restore - expected: the window resets (weak drafts, then normal), not
   corruption.
6. The HIP build of `maya-mm3` on a ROCm host (the compat check passed here; the compile was not run).