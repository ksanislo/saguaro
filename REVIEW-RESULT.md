# REVIEW-RESULT - port-ds4-layer-yield

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978..HEAD` (5 commits: 4 named-path code commits + the REPORT force-added past the
shared exclude, the house way) against PLAN-port-ds4-layer-yield.md and REPORT-port-ds4-layer-yield.md. The
port of upstream ce1a0d426 (PR #1390, on `origin/pr/1390`) onto this tree's diverged `src/ds4` is faithful:
every added line of the PR's diff is present in the committed code except the five adaptations the REPORT
discloses (`saguaro_env` for `ds4_env`, `SAGUARO_DS4_FLOW` for `DS4_FLOW_COPY_DMA`, the `"saguaro ds4: "`
message prefix, the `!bgr` gate on the pause block with its extended comment, and the dropped dead docs
anchor). `check_yield` is byte-identical to the PR's (diffed mechanically, src/ds4/ds4_main.cpp:4764-4884
vs the PR hunk). The PR's `round_turn` hunk is indeed already subsumed: this tree's token loop skips
`a.reading || a.done || a.el_wait || a.inflight` (src/ds4/ds4_main.cpp:3317). The applicability gate checks
out against the survey report copied from the worktree's own git history
(scratch/port-ds4-layer-yield/REPORT-up-maya-1207.md:71,169 - #1390 is top-10 item 1, T10-1, PORT, with the
cited figures): the port rightly did not stop.

## Findings by severity

### Minor (script - fix before the manager's card window, does not block the merge)

1. `scratch/port-ds4-layer-yield/run.sh` check mode never creates its output dir: `check_arms` redirects the
   engine runs to `$OUT/check_on.log` / `$OUT/check_off.log` (run.sh:236,246-247) but only `ab_arms` does
   `mkdir -p "$OUT"` (run.sh:291). The default `$OUT` (`scratch/port-ds4-layer-yield/out`) does not exist on
   a fresh tree, so `run.sh check BIN CONFIG` fails both arms at the redirect (rc 1, "No such file or
   directory") and then reports the misleading "printed no 'yield check:' line" warn without ever running the
   engine. One-line fix: `mkdir -p "$OUT"` at the top of `check_arms` (before the arm loop). Verified by
   reading the committed script; the dry mode (which writes nothing) is unaffected, so the REPORT's dry-run
   evidence does not cover this path.

### Nits

2. `scratch/port-ds4-layer-yield/run.sh` header (run.sh:27-28): "Its 'env' is NOT applied" is true for check
   mode (the script builds each arm's env from scratch), but in ab mode `agent_bench.py` DOES apply the
   config's env (`base = config_env(a.config)` then `base.update(...)` from `--env`, tools/ds4/agent_bench.py:235-236
   - so the script's `--env` switches correctly override the config). The DS4_READER warning (run.sh:217-219)
   covers the consequence; the header's blanket wording is just imprecise.
3. `docs/SETTINGS.md:822` - the new `SAGUARO_DS4_LAYER_YIELD` table row links `[above](#several-requests-at-once)`;
   the anchor resolves (docs/SETTINGS.md:687) but points at the general section, while the bullet the row
   describes sits in the DeepSeek-specific section (docs/SETTINGS.md:720, anchor
   `#deepseek-v41-flash-several-requests-at-once`). Upstream's link text kept as-is; cosmetic only.
4. `scratch/port-ds4-layer-yield/run.sh:33` - `PARALLEL` defaults to 4, but the survey's owed T4 batch says
   "DS4 LAYER_YIELD A/B under `--parallel 3`" (REPORT-up-maya-1207.md:387). The knob is documented; the manager
   should set `PARALLEL=3` for that row.

## Checked, no finding

- **Port fidelity**: mechanical line-by-line comparison of the PR diff (scratch/port-ds4-layer-yield/pr1390.diff,
  commit ce1a0d426) against the committed `src/ds4/ds4_model.cu`, `ds4_main.cpp`, `ds4_model.hpp`,
  `docs/SETTINGS.md` - all hunks present with only the disclosed adaptations; the `lend_hold` ->
  `lend_holdable` + `hold_lent` split keeps the between-parts path's operations and its two stderr messages
  byte-identical (the `when` argument reproduces the old text exactly), and the `held_*` bookkeeping stays in
  the `lend_hold` wrapper so a round's `hold_lent` cannot clobber the between-parts plan (ds4_model.cu:23117-23168).
- **Feature OFF = base behaviour**: every hunk is gated - `ly_run` is set only when `layer_yield > 0 &&
  between_run && between_wants` (ds4_model.cu:24140), `ly_between`/`ly_req` only inside the pause block
  (24227-24263), `forward_par`'s inline path only under `ly_between` (24798-24802). The ungested deltas are
  behaviour-neutral: `layer_pause` returns `true` immediately with no side effects when `!ly_run`
  (1291-1296 - and the `% layer_yield` division-by-zero is short-circuited behind `!ly_run`, which is only
  ever true when `layer_yield > 0`); `cache_tick`'s guard sees `ly_between` always false (14378); the `LyEg`
  guard is a no-op (22219-22223); `read_turn`'s `set_between` arm/clear only assign `std::function`s the model
  never calls when off (ds4_main.cpp:2887-2897,2899). The one real OFF-path delta is the `fresh` table-write
  skip (ds4_model.cu:23153,23158) - analysed safe: `lend_mark[e]==1` implies the entry has been 0 since the
  earlier hold, because the only table rewriters are gated (swap_tick returns early under
  `lend_held || lent`, 14450-14453; the borrow-end paths clear the mark before rewriting, 23560-23583,
  23360-23365) - i.e. it skips a redundant 0->0 `cudaMemcpy`, under the base tree's own "the cache stood
  still" invariant (23964). The REPORT's open question 2 rightly leaves the card `--parts-check` as its proof.
- **Locks / threads / deadlock**: `ly_mu` is never nested (layer_pause acquires it once; the main thread's two
  blocks are sequential); block 2 always clears `ly_req` and waits `!ly_parked` with the predicate rechecked
  under the lock, and the device's wake path sets `ly_parked = false` + notify under the same lock - no missed
  wakeup, no deadlock on the idle-break path either (run ended before a pause layer -> `parked=false` ->
  release is immediate -> fall through). `layer_chunk`/`layer_pause` are reachable only from
  `run_dev_layers`/`run_dev_chunks` (the prompt-chunk path, 21995/22364) - the round's `run_dev` (24835) never
  calls them, so the round (which runs with `ly_req` still true) cannot re-enter `layer_pause`. `ly_eg` is
  written and read on the same thread (the chunk worker sets it under the guard at 22223; `layer_pause` reads
  it; the guard nulls it on every way out; `valid()` checked). `hold_lent`'s stream syncs are safe against the
  parked worker (layer_pause synced the chunk stream before parking; nothing else enqueues while parked).
  `ly_run` is the only plain member crossing threads, ordered by the worker submission (24170) that follows
  its write (24139-24151); `cache_tick`/`ly_between` are main-thread-only (callers 24465/24729/27072 are all
  in `forward_chunks`/`forward`/`step_runs`). The `between_wants()` lambda reads the `Act` flags on the loop
  thread - the same exposure the base's `round_turn` already has. `between_round` is assigned
  (ds4_main.cpp:3633) before the serve loop (3694) and every `read_turn` call site (3023, 3641, 3697, 3718,
  3840) runs inside a lambda the loop invokes afterwards, so the run lambda can never call an empty
  `std::function`; the `set_between` arm/clear pattern inherits `set_yield`'s existing serialisation (the
  DS4_READER reader thread is parked at its piece boundary while the loop thread reads).
- **stdout/stderr interleaving**: the only new engine output is the once-only refusal note (stderr, main
  thread, ds4_model.cu:24146) and `check_yield`'s printfs (single-threaded test); run.sh logs each arm to its
  own file.
- **Generated file**: `serve/qfn_engine.py` untouched; no `serve/` or `saguaro.py` change in the diff - the
  extractor rule is not engaged (as the REPORT says).
- **Tests re-run here (CPU-only, one at a time, venv python, nice -n 19, CUDA_VISIBLE_DEVICES=)** - all match
  the REPORT's claims: `tools/test_settings_doc.py` Ran 5 OK; `tools/test_engine_env_names.py` Ran 8 OK (the
  new `saguaro_env("DS4_LAYER_YIELD"/"_MS")` reads use the house form); `tools.test_hip_compat` Ran 5 OK +
  `tools/check_hip_compat.py` rc 0; `tools.test_check_pre75` Ran 9 OK + `tools/check_pre75.py` rc 0;
  `tools/saguaro/rename_upstream.py --check` over the four changed files: CHECK OK. `test_repeatable_switches.py`
  confirmed not applicable (its SRC is `engines/qfn/src`, tools/test_repeatable_switches.py:23). The syntax-check
  evidence on disk verified: the build copies are byte-identical to the committed sources, and the base/new
  warning logs are 18/56 lines with identical text (only path and line-number shifts) - no new warning from the
  port; `command -v nvcc hipcc` empty, so the first real toolkit build is indeed the manager's.
- **run.sh re-exercised (dry mode only, synthetic config under scratch/review-ds4-layer-yield/)**: the two
  expected check engine commands and the two expected `agent_bench.py` commands print; the config-arg filter
  drops `--pack --serve --parallel --ids --yield-check --no-expert-cache --session-dir --expert-profile-save`
  and keeps the rest; the DS4_READER warning fires; `PARALLEL=9`, the usage and the `dry build` paths behave;
  `agent_bench.py` supports every flag the script passes and its `--env` overrides the config env.
- **Docs claims**: `SAGUARO_DS4_BORROW` on-by-default-on-one-GPU verified (`one_gpu_or`, ds4_model.cu:3160,
  used at 6175/6369); the new bullet sits beside the pieces bullet before Several GPUs; the two table rows'
  defaults (off (0) / 0) match the code's.
- **No paths outside the repo at runtime, no secrets**: run.sh writes only under `$OUT` (repo-relative), reads
  only the config it is given; its `PYTHON` default `/opt/llm/saguaro/.venv/bin/python` is the sanctioned house
  venv the plan itself names (an interpreter path, not a secret; falls back to `python3`). Nothing in the diff
  carries credentials.
- **Commit hygiene**: five named-path commits on `saguaro/q1-port-ds4-layer-yield` (base is an ancestor), no
  Co-Authored-By / Claude-Session / Assisted-by lines, PLAN left uncommitted (excluded), the REPORT force-added
  past the shared `info/exclude` per the recorded house precedent, scratch evidence left uncommitted.

## Cards owed to the manager (nothing GPU-side was run in this review)

Per host class (the plan's 12-07 rule; the REPORT's classes confirmed - T4 sm_75, RX 9070 XT gfx1201 and
single-P40 sm_61 apply, Mac Metal not applicable - DeepSeek-V4.1-Flash has no Metal path):

1. `run.sh build` - the first real compile: BACKEND=cuda ARCH=75 (T4), BACKEND=hip (gfx1201), and
   BACKEND=cuda ARCH=61 if a single-P40 DS4 config exists. (Fix finding 1's `mkdir` first if check mode is
   to be run from a fresh tree.)
2. `run.sh check` - the exactness gate: the ON arm's `--yield-check` (read's logits bit for bit, answers'
   tokens the same, rounds > 0, exit 0) and the OFF arm's default-off sanity (exit 1 with the "(none:" line),
   one GPU (`GPUS=0`), `PARALLEL=3` for the survey's T4 row (finding 4).
3. `run.sh ab` - the speed A/B: `agent_bench.py` off vs on (`SAGUARO_DS4_LAYER_YIELD=1`, `_MS=100`), first-token
   mean/p50/p95 per arm.
4. `--parts-check` on a card once - the `lend_hold` -> `hold_lent` + `fresh`-mark refactor rides the
   between-parts path with the feature off (REPORT open question 2); it is the repo's exact test for it.