# Review of pr-take-3 (b48fcafa2..1f1c29811) - CPU-only, no GPU touched

FIX-FIRST

## Findings, by severity

1. **FIX (critical, breaks the feature it ports): `reduce_rows` computes the wrong sum for every RT > 1 shape -
   all RT rows stored in one unit get the SAME, mixed value.** `src/kernels/cuda/glm_dense_mv.cuh:113-131` folds the
   RT per-row accumulator arrays with one butterfly: at `o=16` a lane takes `v[i] + partner's v[i+n/2]`, which mixes
   *different rows'* partials instead of summing each row over the 32 lanes; the result after `o=16` is identical in
   all lanes (row A's low-lane partials + row B's high-lane partials), so the stores at `:292-297`
   (`rr = lane / (32/RT)`) write one mixed number to all RT rows. `Cfg` (`:134-137`) sets RT=4 for n_in=2048 and
   RT=2 for 4096/8192 - only 16384 (RT=1, `reduce_rows<1>` = the pure warp_sum butterfly) reduces correctly; the
   BF16 rows use `reduce_rows<1>` (`:321`) and are fine. Verified by CPU emulation: `scratch/review/dmv_sim.c`
   replays the kernel's act_of/scale_word/q4_call/s += order against the tree's `dot_q4_K`/`row_dot`
   (`src/kernels/cuda/glm_fast.cu:208-246,648-659`) - the per-lane partials of both rows match the reference
   **exactly** for 32/32 lanes (the per-call arithmetic, the prmt scale decode, the magic int->float and the lane-
   to-call mapping are all bit-right), yet the stored rows are equal to each other and wrong;
   `scratch/review/reduce_sim.c` isolates the butterfly. The header is byte-identical to upstream (verified against
   `scratch/prs/pr1413.diff` modulo the `SAGUARO_GLM_DENSE_MV` rename), so **upstream #1413 carries the same bug** -
   the PR's "bit-identical to mv's kernels" claim (`:2-9`, `docs/SETTINGS.md:104`, the CHANGELOG 1.2.5 #1413 line's
   "KL 0") does not hold for the shapes the kernel exists to run. No current Saguaro card hits it (the gate below),
   but this is exactly what the owed "sm_80+ A/B + KL/top-token identity check" would have caught. Minimum to merge:
   default `SAGUARO_GLM_DENSE_MV` off (or restrict `supported()` at `:362` to n_in=16384) **and** file the
   `reduce_rows` report upstream; the correct form is N separate butterflies with the row stored at lane
   `rr*(32/N)`. Off-vs-on behaviour and the rest of the port are sound otherwise (see below).

2. **MEDIUM (latent, upstream-faithful, unreachable on the shipped templates): the held prefix can leak, un-checked
   and un-prefixed, through the `jstr` streaming arm.** `serve/frontend.py:1666-1668` withholds an undeclared
   field's `"name":` prefix until its value closes, but the `jstr` arm at `:1739-1743` streams value pieces with a
   bare `args(rest)` - no `_raw_prefix` flush, no markup check - when the value arrives as a streaming quoted
   string, producing `"{" "value-piece..."` (no key) and bypassing the rejection; `_close_scan`'s
   `jstr and sval_started` arm (`serve/frontend.py:1771-1772`) likewise closes without flushing `sunknown`, which
   then leaks into the next call's first raw value. This needs a parser with `dsml` set *and*
   `reject_tool_protocol` on: `dsml` is the template's `deepseek` flag (`serve/server.py:6741`, `serve/frontend.py:58`)
   and reject needs `glm_effort` (`serve/server.py:6735`, `serve/frontend.py:55`) - no shipped template has both
   (only `serve/glm5_chat_template.jinja` sets `glm_effort`; it carries no DSML marker), and upstream #1413 has the
   identical gap (its diff never touches the `jstr` arm). Note for the u88 merge and any future DSML+GLM template.

3. **NIT: the ported test class sits below the file's mid-file `if __name__ == "__main__"` block.**
   `serve/test_server.py:3969` runs before `GlmToolProtocol` (appended at `:4144`), so `python serve/test_server.py`
   silently skips it; `python -m unittest serve.test_server` (the CI way) does run it - re-ran here: 215 OK, class
   included. Already acknowledged in REPORT-pr-take-3.md (open question 3); worth moving the block once.

4. **NIT: identity claims restated as fact.** `docs/SETTINGS.md:104` ("every row's sum bit-identical to mv's") and
   the CHANGELOG 1.2.5 #1413 line ("bit-identical", "KL 0") will read wrong for every shape but 16384 until
   finding 1 is fixed - reword alongside it.

## Checked and clean (each against the brief's list)

- **Feature-OFF byte-identity.** #1413: off or unsupported device, `mv()` is untouched - `dmv::engine_take` returns
  before building anything on `SAGUARO_GLM_DENSE_MV=0` (`glm_dense_mv.cuh:383-387`), returns on `cap != 1` below
  sm_80 (`:388-400`), and a failed `launch` returns without marking any job `done` (`:435-438`), so every
  unclaimed job still lands on `mv_kernel_t<12>`/generic `mv_kernel` exactly as before
  (`glm_fast.cu:5830-5894`); the two new lines sit in `#if !defined(MAYA_USE_HIP)` (`:60-61`, `:5693-5695`).
  #1428: with no env set `exl3_nt()` (`exl3.cu:2742-2752`) masks 0 and every launch site takes the original
  `mv_kernel<K2, cb[, true]>` / `win_*_kernel<K2, cb, tk>` template (`:2766-2771`, `:2795-2806`, `:2812-2823`,
  `:3356-3368`); NT is `if constexpr`-separated inside the HIP branch of `load_tiles` (`:458-479`), the CUDA arm
  is byte-identical; the per-device name precedence and the `T <= kTok` window gate match the docs
  (`:2746-2748,2753`, `docs/SETTINGS.md:2077-2090`). #1412: `reject_tool_protocol=False` keeps `scheck_unknown`
  false (`frontend.py:1607-1609`), the key branch emits the prefix as before and `_raw_prefix` returns ""
  (`:1613-1621`) - same bytes, same events. #1417 is timing-only with no setting (`ds4_pool.hpp:102-108`).
- **#1417 wake correctness.** `gen_` is still loaded and compared on every spin (`:104-105`); only the deadline
  read is throttled, so a batch wakes on the spin that sees it and the worst-case sleep transition slips by 256
  pause-spins (a few microseconds against `spin_us_ = 200`). The `start()` store->load fence and the `sleeping_`
  protocol are untouched (`:64-74`). `unsigned spin` wraps cleanly through `& 0xffu`.
- **Locks / threads / stdout.** No lock is added anywhere; `ds4_pool.hpp` takes `mu_` exactly once per path
  (`:109-113`, no nesting). The two new stderr messages are single-`fprintf` one-liners, each once per process /
  per device (`glm_dense_mv.cuh:350-352,396-398`); `exl3.cu`'s per-thread `thread_local int known[64]`
  (`:2743`) adds no shared state; no interleaving risk in the serve change (ValueError path is the pre-existing
  one exercised by the new test on both stream and non-stream).
- **Generated file discipline.** `serve/qfn_engine.py` is not in the diff; re-running
  `tools/saguaro/extract_qfn_engine.py` left the tree clean (byte-identical, 153 definitions) and `engines/qfn`
  is untouched by the branch.
- **Tests really exercise #1412.** `serve/test_server.py:4144-4209` covers both directions: closed schema + closed
  smuggled value, closed schema + unclosed smuggled value (both 400 / error chunk naming the field, and
  `assertNotIn('"edit":', sent)` pins the held prefix), the valid call, an extra field under a schema that does
  not declare `additionalProperties: false`, and an open schema keeping the markup as a value - x stream/non-stream.
  The `+ IM_END` adaptation equals upstream's `<|im_start|>` literal (`serve/server.py:278`). #1417 is exercised
  by `tests/ds4_pool_test.cpp` (all passed). #1413/#1428 have no CPU coverage by nature - and per finding 1 the
  owed sm_80+ identity check is now mandatory, not optional.
- **Base/skip claim.** Re-ran: `git merge-base --is-ancestor v1.1.88 HEAD` false, and all four `origin/pr/<n>`
  heads are not ancestors - nothing was skippable, all four were correctly taken.
- **Names / hygiene.** `rename_upstream.py --check` passes over all eight touched paths; the only added `MAYA_`
  tokens are the allow-listed `MAYA_USE_HIP`/`MAYA_GRID_CONSTANT`; `DS4_EXL3_NT` keeps its upstream spelling as the
  plan asks; no secrets and no repo-external paths in any committed content (scanned the full diff and the
  committed REPORT); no `Co-Authored-By` / `Claude-Session` / `Assisted-by` trailers on the six commits; one commit
  per PR plus CHANGELOG plus report, authors kept.
- **Gate semantics match the plan/docs.** `glm = glm_effort` only, since `glm_dsa` is not a Saguaro template -
  upstream's extra `getattr(self.template, "glm_dsa", False)` (`scratch/prs/pr1412.diff:265`) is always False
  against this tree, so the port is semantically the full upstream gate (`serve/server.py:6735-6736`,
  `_api in ("openai", "web")` as upstream); the smem/smajor gate (`glm_dense_mv.cuh:340-355,388-400`) keeps
  T4/P40/V100/AMD on mv's kernels and prints the explanatory line once on sm_80+ cards under 163,840 B.

## Re-run here (CPU only, one module at a time)

- `tests/ds4_pool_test.cpp` (`g++ -std=c++17 -O2 -pthread -I src/ds4`): all passed.
- `serve.test_server`: **215 OK** (the new `GlmToolProtocol` alone too).
- `serve.test_inkling2_frontend`: **45 OK** (skipped=1).
- `tools/check_hip_compat.py`: clean. `tools/saguaro/rename_upstream.py --check`: clean.
  `tools/saguaro/extract_qfn_engine.py`: re-derives `serve/qfn_engine.py` byte-identical.
- No GPU device or toolchain used: confirmed this fence has no `nvcc`/`hipcc` (`/dev/nvidia*` present, untouched),
  so the report's owed list stands and I add nothing to it except: the sm_80+ A/B is upgraded from "if such a card
  ever joins" to **required-before-trusting-the-feature** per finding 1, and the upstream #1413 report is new work.

## Manager list (unchanged from REPORT-pr-take-3.md, restated)

saguaro-ds4 build with #1417; glm_fast sm_75 build + HIP syntax check of the touched TUs (`glm_fast.cu`,
`exl3.cu`); 9070 XT (gfx1201) A/B of `DS4_EXL3_NT=1/2/3` before any config turns it on; sm_80+ A/B + KL/top-token
identity check for #1413 (now blocking per finding 1); #1417 lane profile.
