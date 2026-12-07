# REVIEW-RESULT - bs1p4-ple-reader

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 0c4602e872a2b4e86fc0faba7f5ae5af103576f6..HEAD` (two commits: e1fbec213 the port -
engines/qfn/src/ngram/ple_reader.cpp, engines/qfn/src/ngram/ple_reader_test.cpp, NOTICE.md; 60040e79d the REPORT)
against PLAN-bs1p4-ple-reader.md and REPORT-bs1p4-ple-reader.md. No correctness bug found in the ported code.
One MEDIUM finding: a new test assertion races the disk's latency and fails spuriously on a loaded machine -
observed twice here, always a false negative (every byte-identity check passed in all runs). Five nits and
observations below. No GPU, no engine, nothing outside the worktree.

## Findings

### MEDIUM

1. **The new block-4 assertion is a race against read latency, not a property of the code -
   engines/qfn/src/ngram/ple_reader_test.cpp:589.** `late_injected > 0` requires at least one 4 KiB O_DIRECT
   completion to arrive within the injected 400 us: a completion is held only when
   `now_us() - issued_us < delay_us` (ple_reader.cpp:269-272, `issued_us` stamped at submit, ple_reader.cpp:160).
   On this box (load averages 46-59 across my three runs; the report itself records the box at load 43 with a
   15-min old-binary timeout) 4 KiB reads routinely exceed 400 us, nothing is held, the count stays 0 and the
   block fails - while the reader is byte-correct and the nap path (ple_reader.cpp:337, 342-343) is never
   exercised. ctest `ple_reader_selftest` has no TIMEOUT/SKIP property (engines/qfn/CMakeLists.txt:1562), so
   the gate goes red on loaded machines. Observed: run A (my rebuild) FAIL :589 at rb=90; run B (the coder's
   own binary, same source) FAIL :589 + :633 at rb=90; run C (my rebuild) rb=90 fully OK, block 4 included.
   The pre-existing 3 ms block (ple_reader_test.cpp:522) has the same structure with a 7.5x margin and passed
   in all three runs - consistent with latencies sitting between 400 us and 3 ms. The report's PASS was
   genuine at the time; the box has stayed loaded since. Suggested hardening (author's call): make block 4
   tolerant of the no-hold outcome (assert bytes + delay-observed only, or probe the read latency first and
   skip), or widen the margin; and re-run on a quiet machine (manager item 1). Not a merge blocker: the failure
   mode is a false negative, the production path is verified by review plus every byte check that ran, and the
   same selftest carries a pre-existing equally load-sensitive check (ple_reader_test.cpp:633, keep-alive
   re-arm timing, untouched by this diff) that fails independently of it.

### LOW / observations

2. **The unwind path frees slots without reaping the underlying reads
   (engines/qfn/src/ngram/ple_reader.cpp:345-364).** On trigger it marks every slot free while the OS still
   holds the in-flight reads; `close` then skips its drain loop (free_slots full, ple_reader.cpp:440) and closes
   the file with reads outstanding. Reachability: on POSIX `DirectFile::wait` with timeout < 0 blocks until a
   completion is pending and never returns negative (direct_file.cpp:355-368), so `n < 0 || (timeout < 0 &&
   n == 0)` is dead code there; on Windows it fires only when GetQueuedCompletionStatusEx fails - a broken-port
   scenario (direct_file.cpp:234). Ported as-is from basalt; the report's open question 2 acknowledges the path
   has no public trigger on our platform layer. No action for this port; if the platform layer ever gains an
   early/negative return, revisit reap-on-unwind first.

3. **A straddling row now enters the row cache on `collect`, not on `finish`
   (ple_reader.cpp:249, 561, 575).** The base code cached whole rows - straddles included - in `finish`
   (base ple_reader.cpp:244, one Use per whole row); the new code caches slices' assembled row from `dst` at
   collect. Between the last slice's memcpy and the collect, a concurrent `issue` of the same row misses the
   cache (check at ple_reader.cpp:494) and re-reads it. Inherent to per-page slicing - a row is whole in `dst`
   only after both slices land, and `finish` cannot know that without cross-job bookkeeping. The report covers
   the adjacent trade (open Q3: a lone straddle is now two 4 KiB reads; open Q4: the dedup count) but not this
   window explicitly. No action; worth knowing when the manager reads the ngram-io remeasure (item 5): slightly
   more reads are possible under concurrent duplicate demand for the same uncached straddling row.

### Nits

4. **`dedup_rows` doc is stale (engines/qfn/include/strata/ngram/ple_reader.hpp:33).** The comment says "rows
   that shared a page already being read in the same ticket"; the counter now counts per duplicate page-slice
   use (ple_reader.cpp:517) - a straddle's tail merging with the next row's head counts 1 where the old
   row-level code counted 0. The header is not in this diff and the report acknowledges the shift (open Q4);
   display-only - the only writer is ple_reader.cpp:517 and the only other mention the declaration (grep).
   Update the comment when the header is next touched.

5. **Half the slab is now unused (ple_reader.cpp:136, 395).** Slots are still `2 * PAGE` (alloc
   `max_inflight * 2 * PAGE`) but every job is one page (ple_reader.cpp:512; keep-alive :200). Harmless (one
   allocation); could be halved in a later cleanup. Not worth changing now.

6. **Pre-existing harness quirk that affects reading the runs (not from this diff): `g_fail` is global and
   never reset between the two row-size runs (ple_reader_test.cpp:32, 760-761), and the summary line prints
   per call (:657)** - so one failure in the rb=90 section prints "row_bytes=110: FAILED" even when rb=110
   itself is clean. Run A shows exactly this (one FAIL :589, two FAILED lines). Log-reading only.

## What checks out (file:line)

**The four fixes, no correctness bug found:**

1. `RowCache::insert` (ple_reader.cpp:64-74): equivalent to the old find()+insert - same set
   (`mix(row) % sets`), same way scan, same replacement pointer; the single hash with the inline scan is
   behaviour-identical (base :64-72 via find at :57-63).
2. Per-page slicing (ple_reader.cpp:499-525): `head = min(rb, PAGE - in_page)` with `in_page` in [0, PAGE) and
   `rb <= PAGE` (ple_reader.hpp:28; enforced at ple_reader.cpp:381) gives a row starting on a page boundary one
   whole-row use (`head == rb`, cached at finish like before) and a straddling row a head+tail pair covering
   [at, at+rb) exactly. The `by_page` coalescing is index-based (safe across `push_back`), the map is unused
   after the sort (:528), and a duplicate row - straddling or not - adds one Use per slice with the dedup
   count per duplicate slice (:517). `finish`: the short-read check uses `u.bytes` (:237), correct for slices
   and for a partial last page (a valid row always ends <= fsize, so `in_page + bytes <= c.bytes`; a short EOF
   read is legal - direct_file.cpp:250-251). The out-of-range, zero-row and cache-hit paths of `issue` are
   unchanged (:479-498). Keep-alive jobs are untouched (:193-203).
3. `open`'s difference-form check (ple_reader.cpp:384-391): equivalent to the old sum form for every
   non-wrapping input (`table_offset <= fsize` and `n_rows * rb <= fsize - table_offset` iff
   `table_offset + n_rows * rb <= fsize` without wrap) and refuses exactly the cases the old accepted by
   wrapping - both `n_rows * rb` wrapping alone and the sum wrapping. The `n_rows == 0` / `table_offset ==
   fsize` edges behave as before.
4. The worker's wait (ple_reader.cpp:326-343): with `delayed` empty - production, since `delay_us` is 0 unless
   fault injection is set (:591-594) - `timeout` stays -1 and `nap_us` 0, identical to the old
   `delayed.empty() ? -1 : 0`. The deadline math is right (`earliest` = min over held completions of
   `delay_us - elapsed`, :330-334; >= 1000 us -> millisecond wait capped at 1 s, :336; sub-millisecond ->
   timeout 0 plus a >= 50 us nap, :337, 342-343). The nap sleeps WITHOUT `mu` (between the unlock at :339 and
   the relock at :344). The unwind branch (:345-364) releases every waiting ticket (`pending = 0`), drops
   queued work, resets the slots and notifies collectors - see LOW-2 for reachability.

**Feature-OFF / unchanged paths:** the port is unconditional (no flag), but for non-straddling rows,
non-wrapping counts and no fault injection the job plan, sort order, bytes counted, cache behaviour and the
worker's wait are equivalent to the base by construction (above), and every byte-identity check passed in all
three runs: the seven formats vs their dequantizers, prefetched-key reuse, nine concurrent reader
configurations vs the mapped reader, straddle, dedup/edges, the 20k bulk ticket, two tickets collected in
reverse, the 3 ms delay, and the five new blocks' byte checks.

**Locks / threads / stdout:** no new threads; no nested acquire of `mu` anywhere in the new code (`cancel_queued`,
`tickets`, `notify_all` and `cache.insert` take no lock; the collect-path inserts run under `mu` at
ple_reader.cpp:561/575 and the worker's `finish` inserts under the same `mu` - mutually exclusive); no new
stdout/stderr writes in the production code.

**Generated file:** serve/qfn_engine.py is not in the diff (four files: ple_reader.cpp, ple_reader_test.cpp,
NOTICE.md, REPORT) - nothing owed to tools/saguaro/extract_qfn_engine.py.

**Attribution and commits (plan header requirement):** NOTICE.md:17-22 carries the basalt MIT attribution
(Copyright (c) 2026 Jesús Gulfo, commit ce7c648a) and both commit bodies carry the same; no Co-Authored-By /
Claude-Session / Assisted-by trailers on either commit (`git log --format trailers` empty); commits are per
step (port, then report).

**Paths / secrets:** no absolute paths and no secrets in the code diff. The REPORT's one outside mention
(/data/llm/logs/... REPORT-bs1.md) is explicitly documented as NOT read (report open Q1); I could not verify
that row either (same constraint) - the port works from basalt ce7c648a's PLE bullet, and the commit's
non-PLE fixes (GGUF reader, serving loop, PPL gate, CLI, hy4 pretokenizer) are out of scope per the plan's
"the PLE part", as the report states.

**Discrimination setup (the report's key claim):** scratch/old_ple_reader.cpp is byte-identical to the base
version (`diff` against `git show 0c4602e8:...`), and scratch/discriminate.cpp covers the two behavioural
cases (wrapping row count accepted; straddle pair 12288 vs 8192 bytes) - the setup behind the report's
discrimination claim is sound. I did not re-run it (not a plan-named module); the two cases are covered by
the deterministic selftest blocks 1-2 here, which passed in all runs.

## Tests run (CPU-only, one at a time, nice -n 19, no GPU)

Rebuilt the plan-named module standalone (the CMake target needs nvcc, absent here - same route as the
report): g++ 14.2 -O2 -std=c++20 -pthread with ple_reader_test.cpp + ple_reader.cpp + direct_file.cpp +
ngram.cpp + dequant.cpp + memory.cpp into scratch/build-review; clean build, no warnings. Three `--selftest`
runs total (load 46-59 across them):

- run A (my build, ~17:35): FAIL ple_reader_test.cpp:589 (block 4, "no read was held back") at rb=90; the
  rb=110 section emitted no FAIL of its own (its FAILED line is the g_fail carryover, nit 6).
- run B (the coder's own scratch/build-bs1p4/ple_reader_test, same source): FAIL :589 and :633 (pre-existing
  keep-alive re-arm timing) at rb=90; rb=110 clean.
- run C (my build, ~17:48): rb=90 fully OK - block 4 included; rb=110 FAIL :633 only.

Every byte-identity and open/dedup/straddle/cache check passed in all runs; the only failures are the two
timing-sensitive assertions (MEDIUM-1 and the pre-existing :633). No other test module was run (the plan names
only the unit test). ple_reader_stress was checked by grep only: it asserts delivered bytes, no stats
(engines/qfn/src/ngram/ple_reader_stress_test.cpp), so the dedup semantics shift cannot fail it.

## Left to the manager (GPU / quiet machine / model artifacts)

1. Re-run ctest `ple_reader_selftest` on a quiet machine - block 4's nap path (ple_reader_test.cpp:577-590)
   failed here in 2 of 3 runs as a false negative; confirm it passes off-load, and decide on hardening :589
   (MEDIUM-1).
2. The full engines/qfn CUDA build (needs nvcc) + `ctest -R ple_reader`, including ple_reader_stress - the
   straddle/coalescing regrouping under load is exactly what the stress module exercises.
3. The real-table check: ple_reader_test --gguf SHARD2 (the 26.8 GiB IQ4_NL artifact), Direct vs Mmap
   bit-identity, with and without --tokens.
4. An on-card decode run with the PLE direct IO path (SAGUARO_PLE / --ple-io direct) and the
   SAGUARO_SSD_KEEPALIVE keep-alive on - confirm the worker's nap/unwind changes do not move decode latency
   and the keep-alive still behaves on real SSDs.
5. Optionally the frozen-corpus ngram-io remeasure (row cache and straddle stats after the coalescing change) -
   mind the lone-straddle two-read trade, the per-slice dedup count and the LOW-3 cache window.

## Verdict rationale

The production change is correct by review and by every byte-identity check that ran; the only failing
assertion is a new test's race against disk latency, it fails safe (false negative, bytes always verified),
and the same selftest carries a pre-existing equally load-sensitive check that fails independently of this
diff. Harden block 4 (or accept it and re-run quiet) and merge.

---
Review run: no GPU, no engine, no nvidia-smi; nothing outside the worktree read, listed or written (scratch/
only, ignored); the only test module run was the plan-named ple_reader_test. REVIEW-RESULT.md force-added
past the shared info/exclude that names this file, the house way for the task's report.