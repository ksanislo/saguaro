# X3 review round 2 (local agent) — QFN conversation-restore speed at HEAD

MERGE-WITH-NITS — all eight findings of the first review are verified fixed at HEAD, every named
CPU module re-runs green here, the off path is byte-identical and the pool logic holds up to a
line-by-line re-read; what remains is five NITs and the manager's GPU/Metal passes. No code
edited; no GPU touched.

Scope: `git diff 9370bb0478a443ae99b4dad8af96a8d151a03b10..HEAD` (20 files, +1290/-53 — steps
1-6 plus the 8-review fix pass c3c81e4f7..4050114a6 and the fix report), against
PLAN-x3-qfn-restore-speed.md and REPORT-x3-qfn-restore-speed.md.

## Round-1 findings: fixes verified

1. **FIX-FIRST Metal link — FIXED (5636d45ac).** `core/park_numa.cpp` is in
   `SAGUARO_METAL_HOST_SOURCES` now (engines/qfn/metal/CMakeLists.txt:102, comment :103); the
   unconditional `park_numa_enable`/`park_numa_on` callers (generate.cpp:5835, :11752) resolve,
   and the file's own deps (`numa.cpp`, `numa_cpus.cpp`) were already on the same list. CUDA/HIP
   get it through `strata_core` (engines/qfn/CMakeLists.txt:453), which `strata_engine` links
   (:697) into `strata` (:885). The link itself stays a manager item (no macOS toolchain here).
2. **FIX-FIRST `<cstdlib>` — FIXED (1732c4c11).** The include is back in
   engines/qfn/include/strata/core/conversation_buffer.hpp (:7), and a TU of that header alone
   passes `g++ -fsyntax-only -std=c++20` here.
3. **LOW numa_bind end-rounded-down — FIXED (d668b691c).** The end rounds UP
   (engines/qfn/src/platform/numa.cpp:133), which matches what the kernel's mbind always did to a
   page-aligned start: the `SAGUARO_NUMA_PLACE` callers (layer.cpp, off this feature) keep their
   ranges' meaning; only the unaligned-base EINVAL case changes (binds from `align_up(p)`). The
   sub-page refusal (:134-137) is unreachable for the 16 MiB segment callers. platform_numa_test
   green.
4. **LOW pool catch-all cleared `P.jobs` under running workers — FIXED (4050114a6).** The catch
   (host_copy.hpp:157-163) releases the pool only when `finished == active` — every worker has
   reported, or none was ever woken (the intended worker-creation throw). Mid-batch the pool stays
   claimed and later copies take the fresh-thread path: degraded, never corrupted. `finished` and
   `active` are read with `P.mu` held on every normal throw path into the catch (the try opens at
   :120 under the lock; the only unlocked instant is inside `P.done.wait_for`, whose predicate
   cannot throw).
5. **NIT copy_pool_threads unlocked — FIXED (6c22a2add).** Locks `P.mu`
   (host_copy.hpp:91-95); its only call site is the quiescent test.
6. **NIT MPOL_MF_MOVE magic 2ul — FIXED (174bf90d6).** Named constant from the
   `<linux/mempolicy.h>` already included (numa.cpp:139).
7. **NIT thrown `emplace_back` in `memcpy_jobs_on_threads` — left verbatim by stated intent**
   (the 11-19 worker the off path byte-matches). Accept: the pool path has the throw handling; the
   spawned path is OOM-class territory by design.
8. **NIT commit-number gap — history.** Agreed, relabelling published commits is worse.

## New findings (all NIT — none block the merge)

1. **NIT — the test's fallback race window is timing-guesswork.**
   conversation_host_copy_test.cpp:135 sleeps a fixed 5 ms and assumes the 16 MiB pool job from
   :134 is still running so the second `memcpy_jobs_pooled` takes the fresh-thread fallback. On a
   fast box the job can finish first and the run silently exercises the serial pool path twice
   (the bytes check still passes; the fallback itself is checked line-by-line and by the
   `P.busy` branch at host_copy.hpp:115-118). A job big enough to outlast the sleep, or a gate
   inside the first caller, would pin the branch deterministically.
2. **NIT — the batched job list leans on an implicit uniformity assumption.**
   `host_copy_threaded` proves the whole list host-side by checking only `jobs.front()`/
   `jobs.back()` (conversation_snapshot.cpp:214-215) — safe for a per-part list (segments of ONE
   buffer), and still safe for the batched list only because `pool_cpu`/`host_end_is_cpu` is a
   per-state all-or-nothing flag (:195-201) and the parked `ConversationBuffer`s are plain host
   memory. True today; one comment at the batch gathers (:480-488, :518-526) naming that
   assumption would save the next reader the derivation.
3. **NIT — one atomic increment per take even with the feature off.**
   `parked_block_pool_take` bumps `park_pool_takes` unconditionally
   (conversation_buffer.hpp:85). Output and bytes are identical off (the INFO field is printed
   only under `park_numa_on()`, generate.cpp:11752-11756), so this is strictly invisible — noted
   only because the brief asks the off path to be provably unchanged.
4. **NIT (report accuracy) — the REPORT claims two test modules that the named configure cannot
   run.** REPORT-x3-qfn-restore-speed.md:49-50 lists `numa_pool_test` and `pool_affinity_test`
   among "all pass"; those targets sit behind other options (engines/qfn/CMakeLists.txt:2489,
   :2553 — not built by `-DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, confirmed in a fresh configure).
   Neither module nor its sources are touched by this branch, and FIX-REPORT.md:70-72 already
   corrects the claim — the REPORT could carry the same sentence.
5. **Observation for the manager's switch matrix — on+`SAGUARO_PARK_FAST=0` changes the wait
   shape, not just the thread source.** `memcpy_jobs_pooled` (host_copy.hpp:110) has no
   wake-shape parameter: with the batch on and park-fast off, the restore's threaded call wakes on
   completion (pool `done`), where the legacy non-park_fast path woke on 20 ms ticks
   (host_copy.hpp:35-68). Bytes and results are identical; the split's `sync`-vs-`copy`
   distribution will differ in A/B #3 beyond the batching itself. Expected, worth knowing when
   reading that card run.

## Checked clean (brief criteria)

- **Feature OFF unchanged.** The per-part restore loops are byte-for-byte the base
  (conversation_snapshot.cpp:491-499, :530-537); the batched blocks sit behind
  `restore_batch()` (default off, conversation_copy.hpp:190-198) and
  `#if !defined(SAGUARO_GPU_METAL)`. `transfer_jobs(..., batched=false)` →
  `memcpy_jobs_on_threads(jobs, nt, fast)` — the 11-19 worker verbatim (diff-verified statement
  for statement: same spawn count shape `wake_on_done ? min(nt,jobs) : nt`, same beats, same
  join). The parked/restored INFO off-branches print the old lines exactly (generate.cpp:
  :11757-11759; :21944-21948 with empty `%s%s`); the split note appends only when `batched > 0`
  (conversation_copy.hpp:227-228); pool take/give with null hooks reproduce the old LIFO exactly
  (conversation_buffer.hpp:71-97 — self-assign + pop is the old `pop_back`; park_numa_test pins
  `pc == pb`); `bind_local`/tags/counters are all behind `h != nullptr`. With
  `SAGUARO_SNAPSHOT_COPY_THREADS=0/1` the batched call fails the `nt <= 1` guard and degrades to
  the same per-job `transfer()`s as off — the `sess_copy_batched`/`batched` proof fields stay
  absent, which keeps the counters honest.
- **Locks.** No nested acquire of any non-reentrant lock: `ParkedBlockPool::mu` (held) → only
  `this_node`'s private mutex (conversation_buffer.hpp:77 → park_numa.cpp:42), never the reverse
  (`bind_local` runs from `allocate` outside P.mu, :317-321; `node_of` takes nothing;
  `park_numa_enable` runs at startup before any take). `CopyThreadPool` uses one mutex; `busy`
  is tested and set under it; workers touch `P.jobs` only between generation wake and
  `++finished`, and `jobs.clear()` happens-after every report (normal exit requires
  `finished == active`). The table `this_node` builds under its mutex is warmed by
  `park_numa_enable`'s own `this_node()` call (park_numa.cpp:81) before serving starts.
- **Threads/stdout.** Pool workers run `memcpy` + the shared moved-counter only
  (host_copy.hpp:98-107) — no printing. Every INFO line is one `printf` + `fflush`; the two new
  notes are single-line `fprintf(stderr)` (conversation_copy.hpp:194-195,
  generate.cpp:5836). The `sess_blocks=`/`sess_copy_batched=` fields ride token-parsed
  key=value lines — the server parser is a `body.split()` dict (engines/qfn/serve/server.py:
  :1554), so extra fields are safe; the inherited-env pass-through reaches both new switches
  like every other SAGUARO_*.
- **Generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the
  diff; re-running `tools/saguaro/extract_qfn_engine.py` reproduces the committed file
  byte-identically (working tree clean after) — nothing owed.
- **Tests really exercise the change.** conversation_host_copy_test runs the shipped
  host_copy.hpp worker and pool (bytes both wake shapes, beats, >threads-than-jobs, one thread,
  gather-into-place, two callers, empty list, pool grow/reuse/no-leak, batched five-parts gather
  through the shipped ConversationBuffer allocator); park_numa_test runs the shipped hooks and
  pool (gate, off-LIFO, fresh bind to the parking node, tags, local-first take, leftover still
  taken, counter pairing) against the real syscalls. The CUDA-side batched call itself is
  GPU-only and is the manager's A/B #1.
- **No paths outside the repo, no secrets** in the diff; scratch/ (this review's logs too) is
  gitignored; commit messages carry no Co-Authored-By/Claude-Session/Assisted-by lines.

## CPU runs here (fresh configure `scratch/build-rev`, plan's
`-DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, one module at a time, at HEAD)

conversation_host_copy_test 15 ✓ · park_numa_test 12 (2 nodes) ✓ · conversation_cache_test 4841 ✓
· conversation_split_failure_test (16 failure cases) ✓ · conversation_file_test 241 ✓ ·
conversation_memory_test 45 ✓ · park_policy_test 76 ✓ · platform_numa_test ✓ (per-node bound
mappings) · numa_cpus_test ✓ — all match the REPORT's counts. `park_copy_bench` builds ✓ (not
run: host-only bench, not a test module). `-fsyntax-only -std=c++20` with the box's real CUDA 13.1
headers: `conversation_snapshot.cpp` ✓ and `generate.cpp` ✓ (no stubs needed); the Metal shape
(`-DSAGUARO_GPU_METAL` + metal_compat shims) clean on `conversation_snapshot.cpp` ✓; the
conversation_buffer.hpp header alone ✓. HIP shape: no `hip/hip_runtime.h` on this box, static
only — `tools/check_hip_compat.py` + `tools/test_hip_compat.py` (5 tests) OK. `park_numa.cpp` is
really compiled and linked (into park_numa_test), not just syntax-checked. No GPU touched.

## GPU tests for the manager (the REPORT's list, endorsed, plus one)

1. `SAGUARO_RESTORE_BATCH=1` A/B on the live box: same parked conversation; compare `sess_ms` on
   `sess_event=restored`; expect `sess_copy_batched=13` and `batched 13 layers`; tokens
   bit-identical.
2. `SAGUARO_PARK_NUMA=1` A/B: park→restore cycles on a pinned serve thread; compare restore
   `sess_ms` and parked-byte locality; `sess_blocks=` rides the parked line.
3. Both together, then `SAGUARO_PARK_FAST=0` — off path must match pre-change logs exactly; on,
   expect the pool's completion-wait shape (nit 5 above) in the split.
4. Conversation checkpoint save/restore A/B unchanged; watch which node the copy pool's workers
   inherit under `SAGUARO_NUMA_PLACE` pinning (the REPORT's caveat).
5. The Metal build/link itself — finding 1 is now statically right but only an APPLE toolchain
   can prove the link.
