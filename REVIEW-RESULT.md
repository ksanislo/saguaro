# REVIEW-RESULT.md — review of port-maya-1045 (ds4 RAM store size classes, upstream PR #1045)

**VERDICT: MERGE**

Reviewed `git diff ec20e9978..HEAD` (7 files: src/ds4/ds4_store.hpp, src/ds4/ds4_model.cu,
tests/ds4_store_test.cpp, CMakeLists.txt, docs/SETTINGS.md, scratch/port-maya-1045/run.sh,
REPORT-port-maya-1045.md) against PLAN-port-maya-1045.md and REPORT-port-maya-1045.md. All checks
below ran CPU-only, nice -n 19, inside the worktree; no GPU, no engine, no nvidia-smi, no CUDA/HIP
binary. No code was edited by this review.

## What was independently verified (not just taken from the report)

1. **Fidelity to the PR.** `git show origin/pr/1045:<file> | diff -` reproduces the report's
   claims exactly:
   - src/ds4/ds4_store.hpp: byte-identical to the PR's HEAD (23500accb) except the 3 house-rename
     lines (namespace `maya::ds4` at src/ds4/ds4_store.hpp:49 and :940, the `saguaro ds4:` log
     prefix at :883).
   - tests/ds4_store_test.cpp: identical except the 7 namespace-rename lines (33-34, 236-240).
   - src/ds4/ds4_model.cu: the whole `init_store` (src/ds4/ds4_model.cu:9540-9666) diffed against
     the PR's (its :8427-8551): exactly the 7 claimed differing lines, all pre-existing tree
     divergences — the `mx_e_off`/`n_exp` layer filter (present already at the base
     ec20e9978, re-checked with `git show ec20e9978:src/ds4/ds4_model.cu`), `SAGUARO_DS4_RAM_TIER`,
     `saguaro_env`, the log prefix ×4.
   - Diffstats match the PR's per-file stats (store 337, model 64, tests 793, CMake 4).
2. **The repo's exact test, re-run by this review.** `g++ -std=c++17 -O2 -Wall -Wextra -pthread -I
   src/ds4 tests/ds4_store_test.cpp` — rc 0, **zero warnings**; run: **`ds4_store_test: ALL OK`,
   rc 0**, 43 test functions (the 12 pre-existing + the 31 the PR adds, counted in main at
   tests/ds4_store_test.cpp:1269-1312), the O_DIRECT-refused fallback path exercised
   (scratch/review-1045/test_out.txt).
3. **The stub-TU syntax check, re-run.** The three region .inc files the coder's stub includes are
   byte-identical to the current HEAD's ds4_model.cu ranges (re-extracted: region1 9548-9581,
   region2 9622-9630, region3 9631-9662 — all match); `g++ -std=c++17 -fsyntax-only -Wall -Wextra
   -I src/ds4 scratch/port-maya-1045/model-stub.cpp` — rc 0, zero warnings, against the REAL
   ds4_store.hpp. The first real nvcc/hipcc compile of ds4_model.cu remains the manager's.
4. **The gates.** `tools/saguaro/rename_upstream.py --check`: "CHECK OK: the rename layer is
   applied" (tree-wide). `tools/test_settings_doc.py`: 5 OK. `bash -n
   scratch/port-maya-1045/run.sh`: clean.
5. **The applicability gate (Q3).** Spot-checked at the cited lines: saguaro.py:8719-8723 (the
   setup writes `--ssd-cache auto` on AMD under Linux for the non-EXL3 DeepSeek GGUFs),
   docs/DIVERGENCE.md:231-235, docs/BENCHMARKS.md:43. The condition is met by the AMD class; the
   plan's "answer first, stop if it does not apply" is satisfied.

## Findings by severity

### Blockers / correctness

**None.**

- **Feature OFF is unchanged (byte-identical path).** Every code change sits behind the existing
  switch: `init_store` is called only under `store_request() != 0.0` (src/ds4/ds4_model.cu:9456-9459)
  and the whole ds4_model.cu diff is inside `init_store` (src/ds4/ds4_model.cu:9540-9666); every
  other store call site is guarded by `store &&` / `store_reads` (e.g. src/ds4/ds4_model.cu:2306,
  :14312, :14745). ds4_store.hpp is reachable only through the store. No other file's behaviour can
  change (docs comment-only, CMakeLists comment-only, tests/run.sh not in the engine path). The
  port adds no new switch and, per the report's evidence (docs/SETTINGS.md:1194 "It changes no
  arithmetic"; the survey and the 11-24 triage both grade it exact), ships ON-as-upstream behind
  `--ssd-cache` (default off) — the plan's rule applied correctly.
- **API migration complete.** The old vector `slot_layout` overload and the no-arg `slot_bytes()`
  are gone; the only callers of the changed API are tests/ds4_store_test.cpp and
  src/ds4/ds4_model.cu (checked tree-wide with `git grep`): the model uses `slot_layout(gl)` per
  layer (src/ds4/ds4_model.cu:9567), `by_count` (:9645-9646), `slot_bytes(layer)`-era APIs
  (`classes()` :9656, `held_bytes()` :9653), and `preload(list, 0)` whose `leave` is now budget
  bytes (0 is size-agnostic). The unrelated `slot_bytes` hits in src/core, src/ik2, src/hy4,
  src/mm3 are other classes' own members — untouched.
- **Locks.** No nested acquire of a non-reentrant lock: the new public accessors `classes()`
  (src/ds4/ds4_store.hpp:230) and `held_bytes()` (:243) take `mu_` themselves and are called only
  from unlocked context (src/ds4/ds4_model.cu:9653, :9656); `preload` uses the internal
  `held_bytes_locked()` (:642) under its already-held `mu_`; `grow`/`take_slot`/`victim`/`shrink`
  all run under the caller's `mu_` as before. The documented `mu_`-before-`q_mu_` order is
  preserved (fill() locks `q_mu_` under the caller's `mu_`, unchanged from the base). `Slot.gen`/
  `Hold.gen` (src/ds4/ds4_store.hpp:116, :584) fix the stale-pin decrement the PR's
  a5393d572 test covers — `release` now checks `sp.gen == h.gen[i]` (:366) and `next` checks
  `sp.gen == h.gen[i]` (:329).
- **Threads / stdout interleaving.** All new log output is one `fprintf` per line, and the new
  per-size-shares line is built into a `std::string` before its single print
  (src/ds4/ds4_model.cu:9655-9662); the store logs on stderr, run.sh sends engine stdout (tokens)
  and stderr (log) to separate files (scratch/port-maya-1045/run.sh:268), so no interleaving is
  introduced or worsened.
- **Generated file.** serve/qfn_engine.py untouched (no engines/qfn change in the diff — the
  generated-file rule is not engaged).
- **Secrets / outside paths.** None in the diff. The only absolute path in the committed script is
  run.sh's `PYTHON` default `/opt/llm/saguaro/.venv/bin/python` with a `python3` fallback
  (scratch/port-maya-1045/run.sh:104-105) — the house convention for card scripts and the run
  brief's own exception; the script is the manager's, not run here.
- **Tests really exercise the change.** The +31 checks target exactly the ported machinery (sizes,
  per-class eviction lru/lfu, shrink, floor/kept-for, by_count, the gen fix's
  hold/release_refilled, the fail/evicted/shrunk class families) and all pass (above).
- **Commits.** The three step commits each touch only their named paths (re-checked with
  `git show --stat`); no Co-Authored-By / Claude-Session / Assisted-by trailers; run.sh committed
  past the gitignored scratch/ with mode 644; the REPORT force-add precedence is disclosed.

### Nits (non-blocking)

- **N1** scratch/port-maya-1045/run.sh:287-289 — the ab verdict's differ-diagnostic reads only the
  first line of each token file, while detection is a whole-file `cmp` (:283). If an engine ever
  printed tokens across several lines, a difference would still exit 2 correctly but the printed
  "first differing token: position …" could under-report. Cosmetic; the exit code (the thing the
  manager grades) is right either way.
- **N2** Observation, already disclosed in REPORT-port-maya-1045.md §6: #1045 is an OPEN upstream
  PR (re-diff against origin/main if it merges changed), and the +24%/+10%/+12% figures are
  upstream's on upstream's hardware — our fleet's gain is exactly what the manager's per-class ab
  measures. Nothing to fix here; noted so the merge does not over-claim the numbers.

## GPU / card tests left to the manager (never run here)

Per the plan's 12-07 rule and REPORT-port-maya-1045.md §5, via scratch/port-maya-1045/run.sh:

- **RX 9070 XT gfx1201 (HIP) — APPLIES, the production class:** `run.sh build BACKEND=hip` (the
  first real HIP compile of ds4_model.cu), `run.sh host BUILD`, then `run.sh ab BIN_OLD BIN_ON
  CONFIG` with `SSD_CACHE=auto` on the production DeepSeek GGUF config; print EXACTNESS (identical
  greedy tokens = bit-identical; a difference falsifies the no-arithmetic claim, exit 2) and SPEED
  on vs off + the load lines' experts-held-at-same-budget.
- **4x T4 sm_75 (CUDA) — APPLIES:** `BACKEND=cuda ARCH=75`, `SSD_CACHE=auto` (the script forces
  the flag on NVIDIA), one card at a time.
- **P40 sm_61 (CUDA) — APPLIES to a single-P40 DS4 build** (`ARCH=61`), if the row is wanted.
- **Mac Metal — NOT APPLICABLE** (DeepSeek-V4.1-Flash has no Metal path).
- On any class: the real nvcc/hipcc build of maya-ds4 and the in-tree ctest ds4_store_test gate in
  a real build dir.

## Verdict

MERGE. The port is faithful to upstream PR #1045 (verified byte-for-byte against the PR's HEAD,
minus the house rename layer), the feature-OFF path is provably untouched, the repo's exact test
and both doc/rename gates pass re-run by this review, and the report's claims — including the
Q3 applicability gate and every disclosure — check out. The two nits above are cosmetic and need
not hold the merge.