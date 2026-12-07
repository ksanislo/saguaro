# REPORT-bs1p4-ple-reader

Plan: ./PLAN-bs1p4-ple-reader.md - item 4 of the bs1 intake's ranked list: PLE reader robustness, ported from
basalt (github.com/jesdga95/basalt, MIT) commit ce7c648a's PLE part, into engines/qfn/src/ngram/ple_reader.cpp,
with a unit test for each failure case it handles. Base: this branch at 0c4602e87 (saguaro/dev). No GPU was used:
the port is CPU-only code, built and tested with g++ at nice -n 19 into a new scratch dir.

## What changed

One commit, e1fbec213, three files:

- engines/qfn/src/ngram/ple_reader.cpp - the four PLE fixes of basalt ce7c648a, ported to our reader:
  1. RowCache::insert hashes the row once and scans the set's ways inline instead of calling find() and
     re-hashing (the commit's "avoid double-lookup/duplication").
  2. Straddling-row coalescing: `issue` now plans every missed row as one slice per page it touches
     (`Use` gained a `bytes` field; every job reads exactly one page), grouped by page offset, so a straddling
     row's second page coalesces with the rows that start there and each page is read once (before: the straddle
     was a 2-page job and the next row's own job read that second page again - 12288 bytes for the pair, now
     8192). A straddling row's two slices are not a whole row, so `finish` copies `u.bytes` and caches only
     whole-row uses; the row enters the cache assembled from `dst` on `collect` (new `TicketState::split`,
     inserted in both the threaded and caller-thread collect paths), as in basalt. The offset sort, the dedup
     stat and the public API are unchanged; `dedup_rows` now counts per duplicate page-slice use.
  3. `open`'s table-size check in difference form (`table_offset > fsize || n_rows > (fsize - table_offset) /
     row_bytes`): a row count whose `table_offset + n_rows * row_bytes` wraps 64 bits is refused instead of
     accepted (the old check passed it and the reader then read past the file's end).
  4. The I/O worker no longer busy-spins at timeout 0 while fault-injected completions are held back: it waits
     until the earliest is due (capped at 1 s) or naps the sub-millisecond remainder (>= 50 us). And if the read
     wait ever ends early (n < 0, or n == 0 on an infinite wait) with reads in flight, the reader fails cleanly:
     error set, queued work dropped, every in-flight ticket's pending released so its `collect` returns instead
     of waiting for ever, slots reset (basalt's unwind, ported as-is).
- engines/qfn/src/ngram/ple_reader_test.cpp - five new selftest blocks, one per failure case (they run inside
  `selftest()` at both row sizes, 90 and 110):
  1. the wrapping row count (~0ull) and a table starting past the end are refused with a message and leave the
     reader closed;
  2. a straddling row plus the row starting on its second page: bytes exact and `stats().bytes == 2 * PAGE`
     (the discriminating check - the old reader reads 3 pages), in both io_thread modes;
  3. a straddling row enters the row cache (cache_size 1 after collect) and the next ask for it is a cache hit
     with no read;
  4. a 400 us injected delay (the nap path, sub-millisecond) is observed and the reads are counted held;
  5. close() with a ticket's reads still in flight (worker mode) returns, and a reopened reader serves rows.
- NOTICE.md - the basalt attribution paragraph (MIT License, Copyright (c) 2026 Jesús Gulfo, commit ce7c648a),
  as the plan's header line requires; the commit body carries the same attribution.

Untracked, not committed (scratch/): the read-only basalt clone (scratch/basalt), the pre-port reader extracted
from git history (scratch/old_ple_reader.cpp), the discrimination check (scratch/discriminate.cpp) and the build
dir (scratch/build-bs1p4/).

## Tests run and results

The plan names the unit tests; the module is ple_reader_test (ctest name ple_reader_selftest). Run one at a
time, CPU-only, at nice -n 19, built standalone with g++ 14.2 -O2 -std=c++20 -pthread into the new dir
scratch/build-bs1p4 (the engines/qfn CMake target strata_kernels carries .cu sources and no nvcc exists on this
box, so the CMake route was not used; the same sources the target compiles were compiled directly):

- scratch/build-bs1p4/ple_reader_test --selftest --dir scratch/build-bs1p4: PASS.
  "ple prefetched-key reuse ... OK", "ple table shared by a prompt thread, a decode window and a single gather,
  9 reader configurations, vs the mapped reader: OK", "ple formats, both readers vs their dequantizers: IQ4_NL
  Q5_0 F8_E4M3 Q5_1 Q8_0 Q4_0 BF16 NVFP4: OK", "ple_reader selftest (row_bytes=90): OK",
  "ple_reader selftest (row_bytes=110): OK" - the five new blocks included (they are inside selftest()).
- Discrimination check (the new cases must fail on the pre-port reader): scratch/build-bs1p4/discriminate_old
  (scratch/old_ple_reader.cpp from git HEAD~1 + scratch/discriminate.cpp) reports "case1: WRAPPING ROW COUNT
  ACCEPTED", "case2: pair read 12288 bytes (want 8192): SECOND PAGE READ TWICE (old behaviour)", rc 1;
  discriminate_new (the ported reader) reports case1 refused, case2 8192 bytes, rc 0. The two behavioural
  failure cases are therefore genuinely covered. (A full --selftest run of the old binary was started first and
  timed out after 15 min at load 43 - the old busy-spin path under nice -n 19; it was killed and replaced by
  the focused check above, which needs seconds.)

No other test module was run (the plan names only the unit tests). ple_reader_stress (ctest ple_reader_stress)
exercises the same reader under load and was left to the manager (below).

## GPU tests left to the manager

None of the ported code is GPU code, but these need the cards / the model artifacts this worktree forbids:

1. The full engines/qfn CUDA build (needs nvcc) plus `ctest -R ple_reader` (ple_reader_selftest and
   ple_reader_stress) as the build-gate form of the same checks - the stress module especially, since the
   straddle/coalescing change alters how pages are grouped under load.
2. The real-table check: ple_reader_test --gguf SHARD2 (the 26.8 GiB IQ4_NL artifact) - Direct vs Mmap
   bit-identity on the real table, with and without --tokens.
3. An engine decode run on a card with the PLE direct IO path (SAGUARO_PLE / --ple-io direct, the
   SAGUARO_SSD_KEEPALIVE keep-alive on) to confirm the worker's nap-until-due change does not move decode
   latency and the keep-alive still behaves on real SSDs.
4. Optionally the frozen-corpus ngram-io measurement (bench/results/2026-09-23-ngram-io style) to re-measure
   the row cache and the straddle stats after the coalescing change.

## Open questions

1. The plan's REPORT-bs1.md (/data/llm/logs/opencode-dev/plans/q1/bs1-basalt-intake/REPORT-bs1.md) is outside
   this worktree and was NOT read (the run forbids paths outside it); the report is not in this repo's git
   history either (searched all refs). The port therefore works from basalt's commit ce7c648a itself and its
   PLE bullet. If the report's table row / ranked-list item names anything beyond that bullet's four PLE items
   (the same commit also fixes the GGUF reader, the serving loop, the PPL gate, CLI tools and the hy4
   pretokenizer), those items are not ported and a later round should reconcile the row.
2. The early-wait unwind (fix 4's second half) has no public trigger on our platform layer: DirectFile::wait
   with timeout < 0 returns only when a completion is pending and never negative (direct_file.cpp), so the
   path is ported defensively (as in basalt, whose wait may differ) and is covered by review plus the delayed
   and close-with-in-flight tests, not by a dedicated unit test.
3. A lone straddling row is now two 4 KiB reads instead of one 8 KiB read (same bytes, one more submit) - the
   basalt trade, taken for the coalescing win; if the card measurements (3/4 above) show submit overhead
   mattering on decode-shaped 16-row tickets, the head slice could be widened back, but that would undo the
   coalescing and is not done here.
4. `dedup_rows` semantics shifted slightly (per duplicate page-slice use, so a straddle's tail sharing a page
   now counts); no consumer reads it beyond stats display.