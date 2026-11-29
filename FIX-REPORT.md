# FIX-REPORT - G7 mm3 elastic (fixes for REVIEW-RESULT.md)

Branch `saguaro/q1-g7-mm3-elastic`, findings of `REVIEW-RESULT.md` (diff 0d2ab4af..b76e31f9) against
`PLAN-g7-mm3-elastic.md`. Every FIX-FIRST finding fixed; the one finding the review itself keeps as an
open question unchanged. One commit per finding group, then this report.

| Finding | Fix |
|---|---|
| 1. Major: trim unregisters at a non-base pointer | a29b4b0ea |
| 2. Minor: rollback unregisters unregistered ranges | a29b4b0ea |
| 3. Minor: SETTINGS.md calls the mmap NOTE silent | a07fb0f14 |
| 4. Minor: gather's default flips with the elastic one, unnamed | 1a1f667dd |
| 5. Minor: `ctx_room` ignores the host steps | no code change (see below) |
| 6. Cosmetic: CMakeLists reindent noise, `kvh_unregister` size semantics | aaf3b151b (+ a29b4b0ea) |

## 1. Major - `kvh_trim` unregistered an interior pointer (a29b4b0ea)

Fixed as the review prescribes: keep each conversation's step intervals and give whole registrations
back at their own bases (QFN's `engines/qfn/src/core/layer.cpp` discipline).

- `src/mm3/mm3_model.cu`: new `kvh_runs` next to `kvh_backed` - each conversation's registration
  starts, ascending, the first 0; `kvh_ensure` appends the grow-time `have` when the grow's
  registrations all succeeded (one `cudaHostRegister [have, target)` per slab array at base `have`,
  unchanged), so the run ends are exactly the historical `kvh_backed` values.
- `kvh_trim` cuts at `kvh_trim_bound(backed, keep, runs)` - the first run start at or past the
  step-rounded request - and unregisters each run `[t_j, t_{j+1})` at base `t_j` from the top down;
  `kvh_backed` becomes the cut (a registration base), so later grows re-register fresh suffixes and
  never land inside a live run. A run the boundary falls inside stays pinned whole (an interior
  unregister is impossible); the first run is never given back, so no conversation can end with
  nothing pinned.
- `kvh_unregister` returns whether `cudaHostUnregister` succeeded and calls `madvise(MADV_DONTNEED)`
  ONLY afterwards - pages are never dropped under a live registration (the old order was the one that
  would have let `state_save` read zeros). A swallowed failure now keeps the pages.
- Teardown (`~Impl`) unregisters every run of every slab at its own base instead of the single slab-
  base unregister that freed only the first step and leaked the rest across an in-process model swap
  (`mm3_main.cpp:393`); it still munmaps the range.
- `src/mm3/mm3_kv_host_growth.hpp`: new pure helper `kvh_trim_bound` (the interval rule, no GPU);
  `tests/mm3_kv_host_growth_test.cpp` asserts the review's property - every trim boundary is a
  registration base - on direct cases (the `[0,S) [S,2S) [2S,4S) [4S,8S)` history from the review) and
  on a grown-deep-and-trimmed-back simulation where each grow's base and each trim's cut must be
  registration starts and `backed` never drops below the first step.

Consequences after the fix: the trim's RAM actually goes back (unregister at a base succeeds), host
reads of kept rows stay valid (no madvise under a registration), and the next grow of a trimmed slot
registers a fresh suffix - the plan's card test 5 (trim after a long conversation, next grow
re-pins) now matches the code; the report's card-test item 5 was extended to check exactly the
mid-run trim case.

## 2. Minor - `kvh_ensure`'s rollback unregistered ranges it never registered (a29b4b0ea)

Same commit, same root cause (missing interval records). The grow now keeps a `made` list of exactly
what this grow registered (pointer + size, each a valid base) and the all-or-nothing failure path
hands those back, last-made first; arrays not yet reached are untouched and no `madvise` runs over a
range this grow never registered. The failed registration itself needs no unregister (CUDA registered
nothing) and is not madvised.

## 3. Minor - SETTINGS.md vs the mmap NOTE (a07fb0f14)

`docs/SETTINGS.md` (`SAGUARO_MM3_KV_HOST_ELASTIC` row): the off-switch list no longer calls the mmap
failure silent - "off silently without it or where the card will not use a registered address
directly, off with a NOTE when the mmap of the range fails", matching the NOTE at the load
(`src/mm3/mm3_model.cu`, "the ... MB address range is not there"). One-sentence doc fix, no code.

## 4. Minor - the elastic default silently turns the gather default on (1a1f667dd)

No behavior change (the coupling is documented bit-identical, DIVERGENCE item 2); the naming the
review asked for:

- load INFO: the streamed KV cache line gains, exactly when the gather slots are opened
  (`el_pos > 0`, `SAGUARO_MM3_KV_GATHER` > 0, int8 K and V), "with the elastic keys the prompt's
  host blocks past the ring gather into VRAM (SAGUARO_MM3_KV_GATHER=1 by default, =0 reads the host
  rows)".
- `docs/DIVERGENCE.md` item 2: notes the gather now runs by default since item 3's default flipped.
- `REPORT-g7-mm3-elastic.md`: step 1 names the coupling under "What changed", card test 1 lists the
  new INFO tail (card test 11 already checks gather parity under the defaults).

## 5. Minor - `ctx_room` ignores the host steps: not changed

The review keeps this as an open question, not a blocker ("consistent with the house pattern"), and
the report's open question 1 already poses it. Admit-then-fail-one-request is the same shape as an
index-key refusal (`mm3_main.cpp` answers ERR for that request only); adding a `kvh_room` to `room()`
is a policy call (it would start refusing requests whose next step would have fit after a trim), not
a defect fix. Left to the plan's owner along with the open question.

## 6. Cosmetic (aaf3b151b, with a29b4b0ea)

- `CMakeLists.txt`: the untouched `mm3_slots_test` block is back at its original 8-space indent and
  the `mm3_kv_host_growth_test` registration matches it - the diff to `CMakeLists.txt` against
  0d2ab4af is now pure addition.
- `kvh_unregister`'s `bytes`: not removed - the unregister itself is sizeless by CUDA's contract, but
  the post-success `madvise` needs the run's size. The semantics the parameter hid are now explicit:
  it returns whether it unpinned, and its comment states that `p` is ALWAYS a run's base, that
  `bytes` is that run's size, and that the `madvise` only follows a successful unregister (a29b4b0ea).

## What was run (each module alone; no servers, no GPU touched)

- Fresh configure + build per the plan's commands in the new dir `scratch/build-fx1` (sm_75):
  `maya-mm3` built exit 0 (twice - after the code fix and after the INFO change); zero warnings from
  `mm3_model.cu` itself (the remaining ones are the pre-existing `mm3_os.hpp` #3012-D /
  `mm3_kernels.cu` #128-D pair the review's own `scratch/build-r1` log carries, in files outside this
  diff).
- `mm3_kv_host_growth_test` ok (now including the trim-boundary checks), `mm3_slots_test` ok,
  `mm3_sampler_test` OK (0 of 13107 differ), `mm3_lane_plan_test` passed - each run alone.
- `mm3_lane_test` not re-run: its three inputs and its `-mavx2 -mfma -mf16c` are identical to base
  and it SIGILLs on this AVX1-only host (report's table, review's re-run).
- `serve.test_server`: Ran 197 tests, OK. `serve.test_priority`: Ran 80 tests, OK
  (`/opt/llm/saguaro/.venv/bin/python -m unittest`, each alone). No server file changed, so
  `engines/qfn/serve/server.py` / `serve/qfn_engine.py` stayed untouched and the extractor had
  nothing to run.
- HIP: no ROCm here, so `tools/check_hip_compat.py` as the plan's stand-in - "every CUDA name ... has
  a mapping" (the fix adds no new CUDA names; the new helper is pure C++).
