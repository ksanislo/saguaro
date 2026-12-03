# Code review - X2 QFN decode-time expert prefetch (`git diff 63c8b66c..d6247c7c`)

**Verdict: MERGE-WITH-NITS**

No correctness bug found; the feature is default-OFF and the off path is unchanged
where it matters; exactness is by construction (the window's own plan still decides who
computes an expert; `take` turns a landed slot into the same kind-0 GPU group a cache
hit already is). Findings are attribution/coverage and small-waste items.

## What I verified myself (CPU only, this worktree)

* Rebuilt and ran the plan's named module `qfn_prefetch_test` one module at a time:
  `g++ -std=c++20 -Wall -Wextra` clean and "all checks passed"; CPU-only `cmake`
  configure + `--target qfn_prefetch_test` + `ctest -R '^qfn_prefetch_test$'`: 1/1 OK
  (artifacts in `scratch/`). 24 checks confirmed in the source.
* The report's nvcc compile-only claims (expert_source/qfn_prefetch/generate in a CUDA
  sm_75 configure) could NOT be re-verified here: no CUDA toolkit in this environment
  (`nvcc` absent; a `-DSAGUARO_ENABLE_CUDA=ON` configure fails). Trusted, not confirmed.
* No GPU was touched. Commits: six per-step commits touch only the files the report
  lists; worktree clean; no Co-Authored-By / Claude-Session / Assisted-by trailers.
* Generated-file rule respected: `serve/qfn_engine.py` and `engines/qfn/serve/server.py`
  are not in the diff at all, and none is needed - the engine child inherits the server
  env (engines/qfn/serve/server.py:1040, 1252) and the new INFO line rides the existing
  multi-kv `INFO ` parser (serve/server.py:1709-1715).

## Findings

### Medium

1. **The prefetch ring's counters and budget are not guess-exclusive with the auto ring**
   - `generate.cpp:12341` attaches any enabled RouterLookahead to the ring
     (`lookahead.set_foresight(fs_swap.get())`) and the look-ahead thread feeds it
     (expert_source.cpp:3312-3313). The look-ahead runs by default on file-tier sources
     (generate.cpp:7962-7975), and its slot-feeding env gate `fs_ahead`
     (generate.cpp:7957-7958) checks only `SAGUARO_FS_SLOTS` - it is false for the X2
     auto ring, yet feeding still happens through the unconditional `set_foresight`.
     Both sources set `by_guess = true` (expert_source.cpp:7022), so `predicted`,
     `predicted_bytes`, `guess_hits` and the "hits on guessed slots" line mix X2 guesses
     with router look-ahead predictions, and both draw on the same per-card
     `SAGUARO_FS_BUDGET` (expert_source.cpp:7095) - look-ahead can starve the guesses
     (`over_budget` will show it). The commit 924039810 message ("compares the guesses,
     not miss-copies") and REPORT open-question 5 (which mentions only the
     `SAGUARO_FS_SLOTS`+prefetch combo) understate this. Correctness is unaffected.
     Suggested for the manager's card rows: one row with `SAGUARO_LOOKAHEAD=0` to read
     the pure-guess counters, or word the counters as "look-ahead or the guess"
     everywhere (the report line already does).

### Low

2. **`SAGUARO_FS_VERIFY=1` coverage shrinks.** The reuse scan now resolves every
   `loading` slot before choosing (expert_source.cpp:7000-7014), while the base loop
   stopped at the first never-used slot; `take()` runs its slot read-back/compare only
   when *it* resolves the landing (expert_source.cpp:6914-6931), so any slot the scan
   flips to `ready` skips the byte-check for that fill. Mostly already true at base in
   steady state (all slots used), but the change extends it to the ring's grow phase -
   the planned `SAGUARO_FS_VERIFY=1` card row (REPORT line 132) may report near-zero
   `verified N ok`. Reads-only, output unaffected.
3. **The hook's `skip` misses non-cache holders.** It checks the cache table and
   `fs->holding` only (expert_source.cpp:5413-5419); experts held by the second GPU
   (`peer->has`), a remote helper, or tail-skipped for this window (`skip_d`,
   expert_source.cpp:5300-5311) are still handed to `predict` - wasted link bytes and
   ring slots (the ring's budget/slots churn), never wrong output. Matters most with
   the default `SAGUARO_ROUTE_TAIL_SKIP=7` on the live T4 config.

### Nit

4. **Log-visible change on a non-feature path:** with `SAGUARO_QFN_PREFETCH` unset but
   `SAGUARO_FS_SLOTS` set, the `foresight swap:` report line rewords and grows
   (expert_source.cpp:7042-7048) vs base. Engine stdout protocol untouched; only that
   stderr line's shape changes for swap-space users (REPORT acknowledges it; Monitor
   log scrapers could notice).
5. Small dead/awkward bits: `steps()/guess_count()/issued_count()` are never called
   (qfn_prefetch.hpp:120-122); when `max_ask` saturates at L+1 the ahead-loop still
   runs `list_locked` (sorts recents) for L+2..L+ahead (qfn_prefetch.hpp:96-104);
   the INFO line omits `pf_log` (generate.cpp:12337).

### Confirmed clean (what the brief asked to check)

* **OFF invariance:** the dispatch hook is `d.pf != nullptr && d.fs != nullptr`
  (expert_source.cpp:5409) and `pf` is set only inside the env-switched block
  (generate.cpp:12316-12342), which is also `#ifndef SAGUARO_GPU_METAL` - correct, since
  Metal compiles generate.cpp with `SAGUARO_GPU_METAL=1` (metal/CMakeLists.txt:62,128).
  `predict` void->bool and `request_locked` ->bool leave base control flow identical;
  the new `init` slot cap (expert_source.cpp:6804) equals base's `from_env`
  `std::min(slots, 64)` (base expert_source.cpp:7041). `ring_pick_slot`
  (qfn_prefetch.hpp:52-62) reproduces base's pick exactly: untouched-first in index
  order, else smallest `last_ref` with the same strict-`<` tie, `kDropped` owned,
  loading/depth-blocked waited; the loading-resolution pass inside the scan is
  byte-identical to base's (expert_source.cpp:7006-7012).
* **Locks/threads:** one consistent order pf->mu_ -> fs->smu_ - `ask` calls
  `skip`/`issue` -> `holding`/`predict` under `mu_` (qfn_prefetch.hpp:94-111;
  expert_source.cpp:6946-6952, 6968-6973); nothing takes pf->mu_ while holding fs->smu_
  (ForesightSwap never references QfnPrefetch; `fill_loop` expert_source.cpp:6876-6901
  touches only fs's own mu_/cv_). No nested acquire of one non-reentrant lock;
  `holding()` reuses `report()`'s const-cast read shape. Multi-stage dispatch shares one
  `pf` under its mutex, as the header says; the record/ask window clock (`completed`)
  handles the pipelined future-stamp case (qfn_prefetch.cpp:36-39, 48-53).
* **stdout/stderr:** one `printf`+`fflush` INFO at start-up before READY
  (generate.cpp:12337-12338); every addition elsewhere is a single `fprintf(stderr)`
  line.
* **Tests exercise the change:** the new decision logic (guess rule + `ring_pick_slot`)
  is what the test pins and what the CMake test block builds CPU-only
  (engines/qfn/CMakeLists.txt:423-433; `qfn_prefetch.cpp` joins `strata_engine` at
  :687 and the Metal host list metal/CMakeLists.txt:96 without wiring the switch).
* No paths outside the repo, no secrets, in the diff or in my commands.
* Plan conformance: the "cache coldest / lent buffers" ring wording was deliberately
  not followed (own Foresight ring, depth-rule reuse instead) - documented and reasoned
  (REPORT 19-32); the plan's "link-idle use" counter exists only as the copies-queued
  proxy. Both are stated in the report.

## Left to the manager (GPU - not run here)

From REPORT 119-133: CUDA engine build+link for sm_75 (T4) and sm_61/P40 (needs a
CUDA-12 box); HIP build; full `ctest` on a build machine; the 4x T4 (+P40 where it fits)
card rows - solo / 2 chats / long read, `SAGUARO_QFN_PREFETCH=1` vs unset, live config -
with the token-for-token exactness gate, the INFO/ring/counter lines, tok/s delta, plus
worth rows `SAGUARO_QFN_PF_AHEAD=2`, `SAGUARO_LOOKAHEAD=0` (per finding 1) and the slow
`SAGUARO_FS_VERIFY=1` byte check (read with finding 2). Default-off check: a regular run
logs nothing new.
