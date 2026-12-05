# REPORT t2 - session_dir_test's "cap" check fails when TMPDIR is on ZFS

Plan: PLAN-t2-session-cap-zfs.md.  Commit: 38e25e5b8 (fix) + this report.

## What changed

**Decision (the plan's first question): the cap keeps counting real disk use.**
The product's count is what fills the disk, so `SessionDir` still measures a file's
allocated blocks (`st_blocks * 512`) by default.  What changed is only how the TEST
measures: through a fake stat seam (the plan's second option).

**The plan's first option (fsync + tolerate the filesystem's reported use) was
measured and does not work on this ZFS**, so it was not taken:

- fsync does NOT settle `st_blocks` here: a 2 MB random file still reported 512
  bytes after two fsyncs; the report caught up ~2 s later on its own (async
  accounting).  Probes in scratch/ (removed after).
- lz4 compresses the test's data pattern to ~nothing: a 1 MB file of repeated
  bytes or of the test's sawtooth fill (`(at+i)*131>>5`, period 8192) reported
  512 bytes.  `data/llm`: compression=lz4, recordsize=128K, dedup=off.

So no amount of syncing makes "blocks*512 == bytes written" true right after a
write there, and the product's own cap decisions read the same lagging report
mid-test.  The seam removes the dependency entirely; the ZFS run and any tmpfs
run now measure the same deterministic figures.

**Product (additive, default behaviour unchanged):**

- `engines/qfn/include/strata/core/session_dir.hpp`: `SessionDir::Options` gains
  `stat_bytes` - one file's on-disk bytes, unset: the file's stat (its allocated
  blocks), as before.  Private helper `disk_bytes_of()` declared.
- `engines/qfn/src/core/session_dir.cpp`: `disk_bytes_of()` (the seam when set,
  else `on_disk_bytes`), used at the two places that measured a file's on-disk
  bytes: `open()`'s q36-save note size and `usage_locked()` (the folder's count
  for the cap).  No other `st_blocks` use in the product.

**Test:**

- `engines/qfn/src/core/session_dir_test.cpp`: `opts()` sets `stat_bytes` to the
  file's size as written (`fs::file_size`); `folder_bytes()` - every cap check's
  independent measure - reads the same source instead of `::stat`.  Every cap
  figure the checks build on (`one`, the stray q36/.tmp sizes, `max_bytes`, the
  floor section's `four`) is now measured, never assumed, and filesystem-
  independent.  The now-unused `<sys/stat.h>` include is gone.  No check was
  added, removed or weakened: still 151.

## Root cause (reproduced)

The cap section wrote a 100000-byte stray file and set
`max_bytes = folder_bytes(d6) - 100000 + one/2`, assuming blocks*512 == bytes
written.  On ZFS the freshly written folder measured ~2 KB (stale + compressed),
the subtraction underflowed uint64, the cap became astronomic, and the append
that should evict the least recently used file evicted nothing:

    FAIL: cap: an append crossing the cap evicts the least recently used conversation

(on tmpfs blocks are immediate and uncompressed, so it passed there).

## Files

- engines/qfn/include/strata/core/session_dir.hpp
- engines/qfn/src/core/session_dir.cpp
- engines/qfn/src/core/session_dir_test.cpp

## Tests run and results

CPU-only; no CUDA/HIP built or run, no engine started, no nvidia-smi.

- Configure: `cmake -S engines/qfn -B scratch/build-qfn -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_CONVERSATION_TESTS=ON` (CUDA off by default; no GPU touched).
- Built target `session_dir_test`.
- Reproduction (pre-fix): `ctest -R "^session_dir_test$"` with TMPDIR on the ZFS
  filesystem - FAILED as above (scratch/ctest-before.log).
- After the fix: rebuilt; the same ctest run PASSED, four consecutive times,
  each "session_dir_test: 151 checks passed" (scratch/ctest-after.log).
- TMPDIR note: the run instructions forbid paths outside the worktree (no /tmp,
  nothing written to /data/llm itself), so the ZFS run used `scratch/zfs-tmp` -
  a directory inside the worktree, on the same /data/llm ZFS dataset (same
  compression and lazy-accounting behaviour, verified by probe).
- `turn_save_test` and `park_release_test` - the other targets that compile
  session_dir.cpp - build clean with the change; NOT run (the plan names
  session_dir_test only, one module at a time).
- serve/qfn_engine.py: no SessionDir references; serve/server.py untouched, so no
  extract_qfn_engine.py run was needed.

## Left to the manager

- The plan's second ctest run, TMPDIR on /tmp (tmpfs): not run here - the
  stay-in-worktree rule forbids /tmp.  With the fix, every byte figure in the
  test goes through the seam (file size as written), so the result no longer
  depends on the filesystem's block accounting and the ZFS-green run should
  carry to tmpfs unchanged; please confirm with
  `TMPDIR=/tmp ctest -R "^session_dir_test$"` in a conversation-tests build.
- The engine (strata) build and GPU runs: none here (cards serve other work).
  The change is CPU-only code and an additive Options field; generate.cpp (the
  engine's only other includer of session_dir.hpp) is unaffected by default.
- The rest of the conversation-test suite (conversation_cache_test,
  session_log_test, ...): not run - not plan modules.

## Open questions

- If the manager prefers the cap to count logical bytes on compressing filesystems
  (a folder of 10x-compressed data "means" more than its blocks), that is a
  product decision; this run deliberately kept the plan's answer (real disk use,
  default stat unchanged) and fixed only the test's measurement.
- The seam is per-`SessionDir` and set by the test's `opts()`; a future test that
  wants real block accounting (e.g. a ZFS-specific integration check) simply
  leaves it unset.
- This REPORT file is named in the ambient git exclude and is force-added per the
  run instructions (precedent: ab7ec6f63), which tools/test_repo_tidy.py flags.