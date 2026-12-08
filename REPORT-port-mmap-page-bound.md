# REPORT-port-mmap-page-bound

Plan: ./PLAN-port-mmap-page-bound.md - item 6 of the up-basalt-1207 intake's ranked list
(scratch/REPORT-up-basalt-1207.md, recovered from git history into scratch/): basalt PR 1781 (BleynChannel,
open) "bound the file pages mapped experts keep", ported EXACTLY (the report's classification: EXACT, risk
low, value medium - stability of long decode runs on SSD-heavy mixtures) into engines/qfn's FileExpertSource -
the engine that runs Qwen4-35B-A3B, and the file the report's item itself cites (expert_source.cpp:6768-6772's
release() comment: POSIX_FADV_DONTNEED made every eviction a re-read from disk, ~200 major faults a second in
decode, so our arena's release uses MADV_DONTNEED - clean unmapped pages the kernel takes back under pressure
first). Base: this branch at ec20e9978 (saguaro/dev). No GPU was used and none could be: this box has no nvcc,
so the port was built and tested CPU-only with g++ 14.2 at nice -n 19 into a new scratch dir, against a stub
cuda_runtime.h (scratch/port-mmap-page-bound/stub/).

The mechanism, in one line: `blob()` hands out pointers into the mapped experts.bin and the OS keeps those
file pages until pressure, so on a small-RAM machine (the plan's Paul's 31 GB) the mapped part of the pack
grows the process's RssFile through a decode. The port adds an LRU page budget for the file-served experts
(`--ssd-expert-cache-mib`), a headroom floor beside it (`--ssd-expert-cache-headroom-mib`: MemAvailable less
the cache's own pages, checked every 32 touches), and the give-back flag (`--drop-expert-pages`:
POSIX_FADV_DONTNEED after the madvise, on evictions and releases). All three default off - upstream's own
defaults, and the port changes no arithmetic, so the plan's switch rule (OFF if numerics change, else ON only
if bit-identical) is satisfied by shipping upstream's defaults: with both limits 0 the cache is off and
`blob()`'s hot path is gated by one relaxed atomic load.

## What changed

Five commits, six files (421a45542, 93d829b74, c278ff761, d61518cc0, 91010ffd7):

- engines/qfn/include/strata/core/expert_source.hpp (421a45542) - the declarations: set_ssd_expert_cache,
  set_drop_expert_pages, ssd_expert_cache_bytes, ssd_expert_cache_evictions; the release() doc for the POSIX
  page drop; the private machinery (SsdCacheNode, note_file_expert, evict_ssd_cache_headroom_locked,
  drop_ssd_expert_locked, drop_mapped_blob_pages, the LRU list + index map + in-vector, the
  budget/headroom/tick/eviction counters).
- engines/qfn/src/core/expert_source.cpp (93d829b74) - the implementation:
  - note_file_expert: tracks every blob served from the mapping in LRU order; past the budget the
    least-recent whole blobs give their pages back (drop_ssd_expert_locked -> MADV_DONTNEED over the
    page-rounded range inside the mapping - a page shared with a neighbour stays, as ArenaExpertSource::release
    keeps it - and, with --drop-expert-pages, POSIX_FADV_DONTNEED after the madvise); the headroom floor is
    checked every 32 touches (the meminfo read is not free) and drops from the coldest until the RAM free
    besides the cache is at the floor.
  - The hooks: blob()'s mapped path - a pointer inside [base_, base_+mapped_bytes_) counts; the RAM
    complement, the staged exchange buffers, the io_blob staging and the GGUF in place's staging do not (their
    pointers are outside the mapping; in GGUF mode mapped_bytes_ stays 0, so nothing counts - matching upstream,
    whose mapped_blob answers nullptr there). blob_stable()'s mapped path counts too (our blob_stable has its
    own mapped path where upstream's delegates to blob()).
  - release() on POSIX: forgets the blob's SSD-cache node, then drops the pages (the place comes from
    mapped_blob, whose bounds and inside-the-mapping checks cover the drop); with --drop-expert-pages the
    fadvise follows the madvise. The Windows working-set trim is unchanged (evictions there forget the node
    only). close() resets the accounting.
- engines/qfn/src/program/generate.cpp (c278ff761) - the three flags (Options fields, help text after the
  --mmap-experts block, parsing after --mmap-experts, wiring in the mmap branch's FileExpertSource after
  open with the start line saying what was set) and the arena-path warning that --drop-expert-pages needs
  --mmap-experts or --resident-experts (this tree's --resident-experts sets --mmap-experts, generate.cpp:3548/
  3561, so both reach the wiring).
- engines/qfn/tests/core/file_expert_source_test.cpp (d61518cc0) - test_ssd_expert_cache, registered in main
  after the native-layout block: the budget evicts to size in LRU order, release forgets its node and returns
  the blob's bytes, the cache switches off and on, --drop-expert-pages drops an untracked blob's pages too
  (the next read comes back from the file), a satisfied headroom floor evicts nothing, close resets.
- NOTICE.md + docs/SETTINGS.md (91010ffd7) - the basalt credit paragraph (after the Strata packs paragraph,
  where the bs1p4/bs1p5 branches carry theirs; HEAD's NOTICE.md did not yet have one): PR 1781, MIT License,
  Copyright (c) 2026 Jesús Gulfo, the four commits named (ef4c6ef2d, d338b8b26, ca49df3ae, 024f7c1b6). The
  engine arguments table gains the three flags' rows after --memory-limit-mib, wording after upstream's
  docs/running.md bullet (which has no counterpart in this tree; the engine's --help carries the same text).

Untracked, not committed (scratch/, excluded): the PR diff (scratch/pr1781.diff, from `gh pr diff 1781`),
the recovered intake report (scratch/REPORT-up-basalt-1207.md), the stub header (scratch/port-mmap-page-bound/
stub/cuda_runtime.h), the test harness (harness.cpp), the build dir (build/: the objects, the weak-symbol
stubs, the two test binaries) and the manager's card script (run.sh).

## Adaptations from upstream (the port is upstream's logic, our seams)

- blob_bytes(layer) replaces upstream's blob_bytes_at(layer, expert): upstream's per-expert sizes come from
  PR #1793's STQ trellis work, whose source carries no license statement (the intake report's Licenses section:
  "do not port code or formats from either without verifying the source license first") - so #1793 is not
  ported, and upstream's head commit 024f7c1b6 ("use blob_bytes_at ... after #1793") is adapted to this
  tree's per-layer accessor. The cache's logic is identical either way (this tree's blobs are one size per
  layer).
- available_memory_bytes(uint64_t&) (this tree's /proc/meminfo reader, expert_source.cpp:498) replaces
  basalt::platform::available_memory(); the floor's arithmetic (MemAvailable less the cache's own bytes, the
  8-round drop loop) is upstream's.
- The fadvise takes the mapping offset directly: this tree maps experts.bin at file offset 0 (open's mmap),
  so there is no upstream file_off_ to add.
- The posix_fadvise is guarded `#if !defined(__APPLE__)` (macOS has none), as the tree's other calls are
  (expert_source.cpp:4508's precedent); the madvise is guarded `#if !defined(_WIN32)` like
  ArenaExpertSource::release's.
- Windows: an eviction forgets the node and gives the bytes back to the budget without touching the working
  set (the trim stays in release() behind SAGUARO_FILE_RELEASE, unchanged).
- The test uses the canonical pack layout (expert_layout_load without native_experts.txt, one BLOB a blob)
  where upstream synthesizes an IQ2_XS/IQ4_NL variable-size layout - the same assertions, our fixtures.
- Upstream's ram_load.hpp change (FileCache::drop; file_cache_floor returns 0 with it) has NO counterpart in
  this tree - QFN has no file-cache-floor mechanism - and is not ported (open question 1).
- Upstream's commented-out 4096 MiB resident default and ssd_expert_cache_given (disabled upstream too) are
  not ported.

One deliberate behavior note for the review: release() on POSIX is no longer a no-op. Upstream's release()
always madvises DONTNEED over the dropped expert's page-rounded range (the fadvise is what the flag gates),
and this tree's ArenaExpertSource::release already does exactly that on the default arena path - so the port
brings FileExpertSource in line with both. The path is live with the flags OFF under --mmap-experts: an
expert the pool moves to VRAM now has its clean mapped pages handed back (the kernel reclaims them; the file
cache keeps them unless --drop-expert-pages says otherwise - the ~200-major-faults/s storm was the FADVISE,
which stays behind the flag). The existing tests' release() expectations hold: GGUF in place -> mapped_blob
answers nullptr -> release stays 0 (expert_layout_test.cpp:238 "GGUF mapped release remains unchanged outside
Windows"), after close -> the bounds check answers 0 (file_expert_source_test.cpp:189), and the Windows arms
are unchanged.

## Tests run and results

No nvcc on this box, so the CMake route was not used (the plan: CPU/syntax tests only). Everything below ran
at nice -n 19 with g++ 14.2, -std=c++20, into the new dir scratch/port-mmap-page-bound/build, with the stub
cuda_runtime.h on the include path:

- expert_source.cpp, expert_layout.cpp, hadamard.cpp and the whole file_expert_source_test.cpp TU compile
  clean: -O2 -Wall -Wextra, zero warnings, zero errors.
- program/generate.cpp: -fsyntax-only clean (zero errors; the two -Wall -Wextra warnings it shows - :10978
  p2p_ok, :17565 w - are pre-existing, the identical lines are at HEAD).
- test_ssd_expert_cache: PASS. Run through scratch/port-mmap-page-bound/harness.cpp (the test file included
  textually with its main renamed, so the test's own fixtures come along and only the new block runs - the
  full binary's other blocks need the CUDA toolkit and a GPU), with TMPDIR pointed inside the worktree
  (the test's TempDirectory defaults to temp_directory_path; the run must not touch /tmp).
- Mutation check (the test must discriminate): a scratch copy of expert_source.cpp evicting the LRU's wrong
  end (.back() for .front()) fails at "re-touching a cached blob did not evict the next victim", rc 1. The
  unmutated build passes, so the block genuinely covers the eviction order.
- Link note: the harness binary links the real expert_source.o/expert_layout.o/hadamard.o plus weak asm
  aliases (build/stubs.S) for the strata symbols those TUs reference but never call on the test path; the
  trap (build/stubs.c) aborts with a message if one is ever reached - the passing run proves none was.
- Doc tests: tools/test_settings_doc.py, tools/test_tuning_doc.py, tools/test_docs_new_engines.py all pass
  (the SETTINGS.md rows are CLI flags, not SAGUARO_* settings, so ENGINE_CHECKED is untouched).
- scratch/port-mmap-page-bound/run.sh: bash -n clean; it is the manager's card script (below).

Not run here (no toolkit, no GPU): the full file_expert_source_test binary (its --rotation-gpu arms and the
rest of its blocks under the real build), any engine run, the CUDA build itself.

## GPU tests left to the manager

scratch/port-mmap-page-bound/run.sh does 1 and 2 (and the optional 3's A/B shape) in order; the items beyond
its reach need the model artifacts:

1. The real CUDA build (./tools/qfn/build.sh scratch/port-mmap-page-bound/card-build, a new dir) plus the
   full file_expert_source_test - ctest -R file_expert_source_test --output-on-failure, and the binary's
   --rotation-gpu arms (the script runs both; GPU=0 skips the arms).
2. An engine decode run with the flags ON under --mmap-experts (or --resident-experts): the same prompt's
   tokens byte-identical to the flags-off run (the port is EXACT), the start line saying
   "SSD expert cache: budget N MiB, headroom H MiB", and - with --drop-expert-pages - no major-fault storm
   (the intake report's measurement of the naive fix: ~200 major faults/s, +8 ms a window; ours gates the
   fadvise behind the flag).
3. The decode-stability A/B on a small-RAM host (the port's motivation - Paul's 31 GB class), SSD-heavy
   mixture, long decode: flags off vs --ssd-expert-cache-mib (a budget the working set exceeds) vs budget +
   --drop-expert-pages; watch the engine's RssFile growth (the problem: it used to grow through the decode),
   MemAvailable against the headroom floor, and the decode tok/s cost of a tight budget (the trade the flag
   names). The script's arms record peak RssFile per arm.
4. The default-path check against a PRE-PORT build (base ec20e9978): release()'s madvise is live under
   --mmap-experts with the flags off, so the same prompt on both builds should give the same tokens and no
   decode-speed change beyond the page-handback effect itself.
5. Windows: the release() change is POSIX-only (the Windows path keeps its trim behind
   SAGUARO_FILE_RELEASE; the new code there is one node-forget call) - the usual win_syntax_check gate over
   the edited files covers the compile.

## Open questions

1. Upstream's --drop-expert-pages also zeroes the resident mode's 4 GiB file-cache floor
   (ram_load.hpp's file_cache_floor: "the pages are given back, so no floor is kept for them"). QFN has no
   such floor mechanism, so nothing was ported; if a file-cache floor ever grows here (the DS4 engine has
   SAGUARO_DS4_* analogues), --drop-expert-pages should zero it there too - upstream's reasoning carries.
2. The headroom floor reads MemAvailable every 32 touches (upstream's cadence, kept): on a host whose
   MemAvailable is noisy the floor can oscillate (drop to the floor, grow back). Upstream ships it as-is and
   so do we; the budget is the stable knob - the intake report's own guidance for this item: "it must be the
   budget, not the eviction".
3. ssd_cache_tick_ is carried but never incremented - upstream has the same vestige (its headroom check uses
   ssd_cache_headroom_tick_); ported as-is for fidelity, not worth a cleanup commit of its own.
4. The intake report notes our 4x T4 box tiers experts through SAGUARO_*_RAM_GB and the give-back paths: the
   cache counts only blobs actually served from the mapping (the complement, homes and top-up do not count),
   so it complements those tiers without interacting with them; no change was needed there.
5. Upstream PR 1781 is still open (BleynChannel); the port cites its four commits ef4c6ef2d..024f7c1b6 as
   fetched on 2026-12-07 (scratch/pr1781.diff). If the PR moves before it merges, a later round should
   re-reconcile - the adaptation points above (blob_bytes, available_memory_bytes, the fadvise offset, the
   Windows branch) are the places our tree would differ from a re-fetch.