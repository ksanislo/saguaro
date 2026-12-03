# REVIEW-RESULT - X7: GLM batched decode on the layer split (elastic contexts)

**MERGE-WITH-NITS**

Reviewed `git diff c13dfb561..HEAD` (commits `f1bf3bb86`, `6150d99ea`, `11a787cd4`) against
`PLAN-x7-glm-batched-decode.md` / `REPORT-x7-glm-batched-decode.md`. No code edited; nothing committed but this file.

## What the diff does (confirmed against the plan)

The plan's gap is exactly where it said: `rows_bind` (src/core/glm_rows.cu:219), `rows_bind_win`
(src/core/glm_mtp_rows.cu:277) and `mtpw_draft_queue` (src/core/glm_mtp_rows.cu:975) bind no sequence and run no
`fast_layers`, so the batched rows wrote past the elastic reservation's backing, and the window scheduler never
priced a round against the budget. The fix: host back-until rules in include/maya/core/mtp_rows.hpp:79-93,
`seq_grow_rows` with counters + INFO line (src/core/glm_multi.cu:931-944), the setting `SAGUARO_GLM_ROWS_ELASTIC`
(src/core/glm_rows.cu:88-92, off by default), grows/pins at the three bind sites, and the scheduler's round price
(generate.cpp:4189-4204). Matches the report's description.

## Verified sound (each checked in source)

* **OFF = unchanged.** Every engine-side call is short-circuit-guarded by `rows_elastic_setting()`
  (src/core/glm_rows.cu:270, src/core/glm_mtp_rows.cu:302, :1040); unset/`0` -> false (src/core/glm_rows.cu:90-91).
  generate.cpp:4202 short-circuits the other way, so the window ready-list is the pre-change loop exactly; the
  three existing `elastic_room` sites carry the identical `+2` (generate.cpp:4257, :4313, :4347 vs the old
  `seq_can_grow(..., +2)` / `ctx_reserve(..., +2 + 4096)`). The hoisted `const int d` in `mtpw_draft_queue`
  (src/core/glm_mtp_rows.cu:1034) reads only `drafts[]` (a `const int*` parameter) and `M->W` - value-identical
  to its old position after the `draft_rows` block. The only off-path addition is an unused `round_wide`
  computation (getenv + arithmetic, generate.cpp:4194-4195) - no observable change.
* **ON arithmetic matches the actual writes.** `mtp_rows_back_tokens` = first position past rows `p..p+k-1`
  (matches `rows_bind_win`'s per-row `r.p = base.p + t`, src/core/glm_mtp_rows.cu:307-310);
  `mtp_drafts_back_tokens` = past cache rows `p0..p0+k-2` (`mtpw_cache_rows` pins `p0+n` at :854) and the draft
  rows at `M->d_p + j = p0+k-1+j`, `j < d` (:1058, :1082). The scheduler price is never less than a real round:
  `M->W = min(1 + setting, ...)` (src/core/glm_mtp_rows.cu:128) bounds the window, `mtp_rows_count` bounds rows by
  `max_ctx - 1 - pos` (generate.cpp:4213-4214), and the nd clamp (generate.cpp:3345-3348) bounds the chain to
  `max_ctx - 3`, so `seq_grow`'s "positions exceed the context" error (src/core/glm_multi.cu:852-855) is
  unreachable from these call sites; `round_wide = 2W-2 >= ` both the row grow and the chain grow for `W>=2`.
  The `el_step_positions` step-ahead can only over-back (never past `max_ctx`, src/core/glm_multi.cu:857-863);
  `seq_grow` falls back to exactly the asked positions when the step does not fit - the budget `seq_can_grow`
  prices with the same `el_need_bytes` helper (:946-965 vs :859-862).
* **Grow-then-pin order mirrors the token path** (fast_layers: src/core/glm_fast_path.cu:7755-7756;
  rows_bind: src/core/glm_rows.cu:270-271), and `kv_pin(const KvStream*, end_pos)` matches the `p + n` exclusive
  form used there (include/maya/core/glm_model.hpp:730). `ctx_reserve` clamps to `max_ctx`
  (generate.cpp:3682); request admission keeps >= 8 positions of headroom (generate.cpp:3829), so the
  `max(2, ...)` floor near the context end never fires spuriously.
* **Locks / threads: no nested acquire of the non-reentrant `el_mu_`.** `seq_grow` takes it only after
  `seq_activate` returns (src/core/glm_multi.cu:848-850); `kv_ctl_ring` (:894) and `seq_backed` (:1014) take no
  lock; `rows_bind`, `rows_bind_win`, `mtpw_draft_queue` hold no lock at the new calls. Under `SAGUARO_GLM_MTPW_CREWS`
  exactly one worker per part runs `mtpw_part` -> `rows_bind_win` (front queues parts 0..np-2,
  src/core/glm_mtp_rows.cu:517-523; back queues the last, :666-668), each part's `seq_grow_rows` touches only its
  own `el_`/`el_mu_`, and the host's `mtpw_draft_queue` runs after the stage-tag handshake (`rows_crew_wait`,
  :561-573) - no overlap on a part's counters or elastic state.
* **`serve/qfn_engine.py` untouched** (not in the diff); no `engines/qfn` changes. No secrets, no paths outside
  the repo in the diff; scratch stub header self-labelled "NOT committed" and `scratch/` is git-ignored (clean
  `git status`).
* **Plan's extra asks:** INFO counters that prove the feature ran - present (src/core/glm_multi.cu:937-942);
  SETTINGS row + CHANGELOG bullet per house rule; `tests/core/mtp_rows_test.cpp` is in the cmake test list
  (CMakeLists.txt:840), so the manager's build runs the new checks. `docs/PERF-LEDGER.md` and
  `logs/strata/FUTURE-IMPROVEMENTS.md` are genuinely absent from this worktree (verified) - the ledger row /
  "may win on other cards" entry stays open, as the report says.

## CPU runs taken here (one at a time, no GPU touched)

| check | result |
|---|---|
| `g++ -std=c++20 -Iinclude tests/core/mtp_rows_test.cpp` rebuilt from committed sources, run | **mtp_rows_test: all passed** (exit 0) |
| `/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py` | **OK**, 5 tests (exit 0) |
| `tools/check_hip_compat.py` | **pass** (exit 0) |
| `tools/check_pre75.py` | **pass**, 167 sources (exit 0) |

Not reproducible in this environment: the report's `nvcc -c -arch=sm_75` TU compiles and
`g++ -fsyntax-only generate.cpp` (no CUDA toolkit on PATH here; generate.cpp:21 pulls
`cuda_runtime.h` via include/maya/kernels/glm_fast.hpp:16). Types used by the generate.cpp hunk were checked
against the header instead (`seq_max_ctx`/`seq_pos` return `int64_t`, glm_model.hpp:1018-1022; all four
`elastic_room` call sites updated). The full cmake build and the nvcc compiles stay on the manager's list.

## Findings by severity

**Blocker / High / Medium: none found.**

Low:

1. *INFO-line cadence comment vs code.* The counters `rows_el_grows_` / `rows_el_positions_` are per
   `Glm5Model` (include/maya/core/glm_model.hpp:1087), so the "first, then every 64th" line (src/core/glm_multi.cu:939)
   fires per **part's** first grow, not per sequence's first grow - the comment at src/core/glm_multi.cu:928-929
   ("one a sequence first needs it") and REPORT section 2 ("once per sequence's first grow") overstate it.
   Behavior is fine; the wording should be fixed wherever this is next touched.
2. *REPORT section 4 count.* "22 new back-until checks": tests/core/mtp_rows_test.cpp:112-137 adds 15 `check()`
   calls (3 + 7 + 4 + the property). Report accuracy only.
3. *Non-atomic stat counters* (include/maya/core/glm_model.hpp:1087) - formally a data race; per the flow above
   nothing actually overlaps, and the report discloses it (section 7.5). Leave as disclosed; make them
   `std::atomic<uint64_t>` the moment anything reads them concurrently.

Informational (disclosed by the coder, confirmed here):

4. The `--kv-streaming` host-row pin fix for window rows t >= 1 and the draft rows rides the same switch
   (src/core/glm_mtp_rows.cu:305, :1044) - with the switch off (the default) both latent faults the report names
   (unbacked VA writes and the P125g pin gap) stay live on rows/windows over the elastic state. That is the
   plan's off-until-card-test contract, but the manager should know the off arm is *not* "correct without the
   grow" (REPORT section 7.4; card test 4 reproduces it).
5. With the switch ON the window scheduler can now end a request at budget pressure
   (generate.cpp:3726-3727) and `ctx_reserve` may `multi_drain()` the in-flight groups mid-ready-list
   (generate.cpp:3686 -> :3384-3397) - same shape as the existing rows/token paths; a mid-step `seq_grow` refusal
   after the price passed resets the engine via `multi_fail` (REPORT section 7.3).
6. The round price uses the setting's bound `setting + 1` while the real `W` is also clamped by
   `kWinMax`/`multi_mtp_cap()` (src/core/glm_mtp_rows.cu:128) - conservative (over-prices, may end a request
   marginally early on a budget-tight card), never under-prices.
7. `check_hip_compat.py` prints a `SyntaxWarning: 'int' object is not callable` line before its pass - traced
   here to the tool's own eval of `__has_include`/`__has_builtin` #if lines at pre-existing sources
   (src/ik2/ik2_main.cu:46, src/ds4/ds4_main.cpp:52, include/maya/hip_compat/intrinsics.hpp:26), none of them in
   this diff. Cosmetic, unrelated to this change.

## GPU tests left to the manager

As listed in REPORT section 5, items 1-10, in short: full cmake build (CUDA + AMD, the TUs were never linked
here); off-arm bit-identical greedy bench vs dev baseline; on-arm sanity + the `glm rows elastic` line in a
budget-tight run + greedy equality with the off arm; the fault repro (small `SAGUARO_GLM_ELASTIC_KV_GB`, 2-4
long chats through `SAGUARO_GLM_SPLIT_ROWS`/`SAGUARO_GLM_MULTI_MTP`, faults off / clean on);
`--kv-streaming` x windows x `SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS` 1/0; shadow cache beside rows/windows;
`SAGUARO_GLM_MTPW_CREWS=1` on 4 GPUs; HIP/RDNA + `SAGUARO_GLM_HIP_VMM` run; P40/sm_61 build + rows smoke
(ROWS_ATTN steps down there); the speed A/B per the plan headline.
