# qfn-ask-cap-142 - report

## What changed

Both host-grow asks now go through one pure function, `cap_host_grow_ask(end_cell, max_cells)` =
`min(end_cell, max_cells)` (engines/qfn/include/saguaro_qfn/program/window_plan.hpp:86), capped at the
*state's* `max_cells`, not a session/pool figure:

- `engines/qfn/src/core/verify.cpp` - `host_grow_rows`: caps `launch_end_cell(pos[t], max_t_)` per state
  inside the state loop (was `host_grow_end_cell(..., sx->max_cells)` at session level). `host_grow_solo`:
  caps per state inside its loop (was one `min(end_cell, ss_->max_cells)` before the loop).
- `engines/qfn/src/core/mtp.cpp` - `host_backed_grow`: uses `cap_host_grow_ask(end_cell, st_.max_cells)`
  instead of its own inline `min`.
- `host_grow_end_cell` is kept as a thin delegate to `cap_host_grow_ask` (no second copy of the rule).
- `engines/qfn/tests/program/window_plan_test.cpp` - new `cap_host_grow_ask_test()`.

No other behaviour change: the cap binds only when the raw ask runs past `max_cells`; below it the ask is
unchanged. This unifies the partial fix already in-tree (5b3cc8ca2e, verifier rows/solo inline caps).

## Tests run (CPU only, one at a time)

- `window_plan_test` (compiled with `g++ -std=c++17 -I engines/qfn/include` + the 5 `src/spec/*.cpp`
  files, output in `scratch/`): **all passed**, after both commits.
- Fails without the cap: recompiled against a scratch copy of the header with the `min` replaced by the
  raw ask - 7 new checks plus the pre-existing `host_grow_ask_at_the_end` checks failed, exit 1.
  Test covers: at the limit (exactly, `max+1`, launch/drafter ask from the last cell), just below
  (`max-1` and landing exactly on the limit), far below (100, 0), and two chats with different limits
  (262144 vs 32768) sharing one raw ask and each with its own last cell.
- CUDA syntax-only: configured `engines/qfn` standalone with
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, then ran the
  `compile_commands.json` commands for `verify.cpp` and `mtp.cpp` with `-fsyntax-only`: **both exit 0**.
  (These are host `.cpp` files; no GPU was used - compile only, nothing run.)
- sm_61: **not checked** - no CUDA 12.9 toolchain found (only CUDA 13 / 13.1 present, and CUDA 13.1
  rejects `compute_61` at configure: "Unsupported gpu architecture 'compute_61'"). Per the plan this
  does not block the job.

## Not run here (for the manager / integration)

- HIP syntax check: not run - the prescribed configure needs toolchains outside this worktree and there
  is no HIP `compile_commands.json` in the tree. The change is backend-independent (a pure header function
  plus calls in headers both files already included); the integration's full HIP sweep covers it.
- Card run (FOLLOWUPS-141, qfn-ask-cap): a chat at `pos0 + T == max_context` must end as `length`, not
  wait 120 s and end as `memory`. No card run done - none is possible in this job.

## Open questions

- None blocking. Whether `host_grow_end_cell` should be dropped now that no production caller uses it
  (only the test) - left as a documented delegate to avoid churn.
