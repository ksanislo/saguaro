# REVIEW-RESULT — arch14-d-platform (1.4 phase 1 design: the one platform layer)

MERGE-WITH-NITS

Read-only per REVIEW-BRIEF.md over `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD`; this file the
one write. Verdict line first, findings by severity after it.

## Scope and method

- The diff is ONE commit (`bac6e0605`, author+committer Ken Sanislo), ONE new file:
  `docs/design/arch14/D-platform.md` (+460). Design-only, exactly the plan's terms
  (PLAN-arch14-d-platform.md: "DESIGN ONLY ... Commit the doc only ... No builds, no GPU runs").
- Method: read the whole doc; re-verified its file:line citations against the tree at HEAD (the diff adds
  one doc file, so every cited file's bytes are the base's); independently re-derived the doc's counts
  (comment-stripped `cudaHost*` occurrences, hy4's cuMem/hipMem occurrences, the two pool line counts);
  checked the two `direct_file.cpp` copies' divergence with a namespace-normalised diff; checked commit
  hygiene and the plan's constraints from git. No code was edited, nothing was built, nothing was run.

## The plan's terms, checked

- [x] The doc is at the plan's named path `docs/design/arch14/D-platform.md` and is the only committed file.
- [x] Named-path single-file commit; no attribution trailers (message scan for co-authored/claude/assisted:
  0 matches; author == committer == Ken Sanislo).
- [x] REPORT/PLAN not committed: both are ignored by task-specific entries in the shared exclude
  (`git check-ignore -v`: exclude:858 `PLAN-arch14-d-platform.md`, exclude:859 `REPORT-arch14-d-platform.md`);
  the report's account of this matches the tree.
- [x] No builds, no GPU runs: the diff is a doc; nothing else changed. (None run by this review either —
  see "Tests run" below.)
- [x] Content covers the plan's list: the API's named items map onto §3 (pinned alloc → §3.1 `memory`,
  mmap → §3.2 `arena`, direct I/O → §3.6 `direct_file`, VMM/granule arena → §3.3 `vmm` + §3.2, threads/
  affinity → §3.4, NUMA → §3.5, file locking → §3.8; plus `host` §3.7 and `misc` §3.9), per-OS backends
  (Linux/Windows/macOS matrix) → §4, migration order engine by engine (steps 0-8) → §6, tests → §7. The
  nine sub-libraries are PLAN-DRAFT 1.3's seven (scratch/PLAN-DRAFT.md:52) plus `numa` and `lock` from the
  task plan's own API list — the doc's mapping sentence says so and it checks out.

## The brief's checks

1. **Correctness bugs.** None. Every substantive claim in the doc survived re-verification against the
   tree (the citation list below; ~100 file:line cites spot-checked across all nine sections). The two
   load-bearing numbers were re-derived independently: the 306 comment-stripped `cudaHost*` sites
   (64/63/135/27/17 over ds4_model.cu/hy4_model.cu/ik2_main.cu/mm3_model.cu/ling_model.cu — exact match,
   D-platform.md:85) and hy4's "57 cuMem*/hipMem* occurrences over 49 lines" (exact match, :161). The
   doc's internal structure is consistent: the §3 absorb tables, the §5 build-time→run-time table, the §6
   migration steps and the §7 test lists reference each other without contradiction, and the §8 boundaries
   match what §3 claims to absorb.
2. **Feature OFF unchanged (byte-identical paths).** Trivially satisfied: the diff contains no code, so
   every code path is byte-identical to the base. `serve/qfn_engine.py` is untouched (the diff's only file
   is the doc); note `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` do not exist in this
   tree (`tools/saguaro/` holds `check_monitor.py` + fixtures), so the generated-file rule is moot and
   honoured.
3. **Locks, threads, stdout interleaving.** No code, so no runtime concern. The doc's lock design (§3.8,
   :274-283) is coherent: `acquire/try_acquire/alive/release/advisory/create_new`, liveness via
   `kill(pid, 0)` matching the engine's existing check (engines/qfn/metal/src/engine/window.cpp:560), and
   the Python tools deliberately NOT forced onto a shared module this phase (OQ-5). One wording INFO below
   (INFO-1) on the lock-file format.
4. **Generated file changed only via source + generator.** Moot — see item 2.
5. **Tests that really exercise the change.** N/A for a design-only diff; the plan names no test modules
   and forbids builds ("No builds, no GPU runs", "Commit the doc only"), so none were run — there is
   nothing executable in the diff. What WAS verified: every test registration the doc's §7.1 cites exists
   at the cited line and the "trapped" claims are true (root `platform_memory_test` CMakeLists.txt:2035-2036
   links `maya_core` + the GPU runtime; qfn twin engines/qfn/CMakeLists.txt:1581-1582 links `strata_core` +
   the GPU runtime), and the §7.2 numbers (+76 root / +~119 qfn) match the gpuless-ci source
   (scratch/gpuless-ci.md:187/:191/:208).
6. **No paths outside the repo, no secrets.** Clean: the doc uses repo-relative paths only (scan for
   `/data`, `/tmp`, `/opt`, `/home`, Windows paths, secret-ish tokens: the only "token" hits are
   `strata_tokenizer`, D-platform.md:299/:428).

## Findings

No HIGH, no MEDIUM. Five nits, all citation precision or wording; none blocks the merge.

### LOW (citation precision in the doc)

- **LOW-1** `docs/design/arch14/D-platform.md:231` — the cache-vs-direct bullet writes "(strata
  `memory.cpp:161-262`: `file_cache_keeps` :54, `file_tier_prefers_direct` :73, `read_ahead_enabled` :81,
  `advise_willneed` :84/:86, `proc_io_sample` :268 ...)". The symbol line numbers :54/:73/:81/:84/:86 are
  in the HEADER `engines/qfn/include/strata/platform/memory.hpp` (the inline pure rules), not in
  `memory.cpp`; `engines/qfn/src/platform/memory.cpp:161-262` holds the platform implementations
  (`read_ahead_enabled` :161/:238, `advise_willneed` :162/:163/:246) and only `proc_io_sample` :268 is a
  cpp cite. The inventory the doc draws on cites it correctly (scratch/arch14-platform-dup.md:62 separates
  the two files); the doc's compression attributes header lines to the cpp range. All symbols are
  findable and the claim is true — a reader greps the name and lands on it either way.
- **LOW-2** `docs/design/arch14/D-platform.md:214` — "I/O workers pinned via
  `aux_cpus::pin_current_thread()` (`engines/qfn/src/platform/direct_file.cpp:188,314`)". The first site
  :188 (Windows pool) is exact; the second is `:320` (the Linux pool, block from :319), not :314 — :314 is
  the `#endif` of the macOS open branch. The claim itself (both worker pools pin) is true and was verified
  by a namespace-normalised diff of the two copies, which differs in exactly the three ways the doc (via
  the inventory) says: the `aux_cpus.hpp` include, the two pin calls, the F_NOCACHE branch (:309-312 vs
  maya's plain open).
- **LOW-3** `docs/design/arch14/D-platform.md:179` and `:313` — "Linux-only with no-op stubs :416-424"
  (and §4's "aux_cpus' no-op stubs :416-424 are the pattern"). The stub block in
  `engines/qfn/include/strata/platform/aux_cpus.hpp` runs :416-430 (:425-430 are the `enabled` /
  `place_off_host` / `release_host_inheritors` / `allowed_cpus` / `plan` / `set_topology` stubs). The cited
  range covers the first half; the pattern claim is true.

### INFO

- **INFO-1** `docs/design/arch14/D-platform.md:271` — "one documented lock-file format — pid + start tick,
  the nightly/repack convention". The actual nightly convention writes pid + a wall-clock start TIME
  (`tools/maya_nightly.py:202`: `f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M')}\n"`), and the liveness
  check reads field 0 only (maya_nightly.py:197-198; window.cpp:559-560 `fscanf "%ld"` + `kill(pid, 0)`).
  "Start tick" could be misread as the process-start-ticks value from `/proc/<pid>/stat` (a pid-reuse
  guard); the existing convention's second field is informational. OQ-5 (the format's Python side) is the
  right place to pin the exact format when the layer lands.
- **INFO-2** `docs/design/arch14/D-platform.md:363` — the engine-private region for Ling is cited as
  "`ling_sys.hpp:528-693`". The region (ExpertProfile :528 … cal-store) ends at :691-692; :693 is the
  start of `host_name()`, which the SAME step's switch list moves to `platform::host` (§3.7 absorbs it,
  D-platform.md:252). A one-line overshoot on a region cite; no ambiguity in practice.

## Citations verified (summary)

Re-verified against the tree at HEAD; all accurate unless listed above:

- §2 wiring: CMakeLists.txt:691 (`maya_core` compiles `src/platform/memory.cpp`), :742 (`maya_kernels`'
  source list's `src/platform/direct_file.cpp`), :1009/:1201/:1221/:1485/:1643 (the five engine
  executables), :2555-2660 (the qfn ExternalProject region; `-DSAGUARO_ISA_FLOOR` :2571, test flags :2572,
  the Linux-only-tests comment :2574-2577); engines/qfn/CMakeLists.txt:520 (`strata_core` compiles
  `src/platform/{memory,numa,numa_cpus}.cpp`), :258-262 (hip_compat include dirs).
- §3.1: maya memory.hpp:21/24 + memory.cpp:15/54/61/71; strata memory.hpp:23/28/31 + memory.cpp:24/63/106/
  168 (`memlock_limit_text`)/185/199/219; PinnedArena twins include/maya/core/pinned.hpp:25 +
  engines/qfn/include/strata/core/pinned.hpp:49, PadMap :159, `arena_no_register`/`SAGUARO_ARENA_PIN_GIB`;
  ds4_os.hpp:556/617 (`anon_alloc`/`anon_free`), :631/653 (`huge2m_free`/`huge_alloc`); ling_sys.hpp:43/57;
  numa.cpp:175/190/203; the 306 `cudaHost*` count re-derived (exact).
- §3.2: granule_arena.hpp:61/70/115/145/163/175/184/194/205 + gate :49; address_range.hpp:25/35/46/56 +
  layer.cpp's HostPool (:696, `reserve_range` use :730); mm3_os.hpp:130 (`pg = 4096` hardcoded, :131)/113/
  153; ling_sys.hpp:71 (`sysconf` :78); ds4_os.hpp:410/313/330/307/443/508/372; vmm_grow.hpp:34/44/54/84/96;
  mm3_kv_host_growth.hpp:24/33/41/51; hy4_elastic.hpp:31/60/66/73/80.
- §3.3: vmm.cpp:32-34/246+/319-321 (the inline 2 MiB floor)/128/330/433 (the no-VMM refusal); vmm.hpp:29;
  glm_multi.cu:52-90/64/87/184; mm3_vmm.hpp:106/187; ling_vmm.hpp:27/152; ik2_vmm.hpp:35; ds4_elastic.hpp
  (:28 `#if !defined(MAYA_USE_HIP)`, Pool CUDA :81, `#elif defined(SAGUARO_DS4_HIP_VMM)` :343, hip_* :369-511,
  Pool HIP :521, `#else` :787, fallback Pool :788); ds4_peer_vmm.hpp (`cuMemSetAccess` :61/:132); hy4_model.cu
  kv_reserve_rows:4370 / kv_grow_rows:4458 + 57-occurrences/49-lines re-derived (exact); `hip_alloc_step` x4
  (glm_memory.hpp:416, hy4_elastic.hpp:108, ling_elastic.hpp:29, ds4_elastic_hip.hpp:21) with the
  cross-referencing comments; the five probe blocks CMakeLists.txt:873-902/1048-1077/1238-1267/1498-1528/
  1672-1701 (all five start+end lines).
- §3.4: aux_cpus.hpp all 16 cited symbols (:52/87/119/138/220/237/245/257/266/277/318/329/352/359/366/385)
  + the "Header-only on purpose" comment (:18); numa_cpus.cpp:16/37/50; thread_name.hpp:22/24 (and the maya
  tree has none — `find include/maya -name 'thread_name*'` empty); ling :199/208/223/346/368; ds4 :676/686/
  699/707 (+ `GetLogicalProcessorInformationEx` :711-713, first-64-CPU limits :678/:688); mm3 `pin_self`
  :146; `cpu_relax.hpp` (maya_cpu_pause/maya_store_fence); pools 576 vs 1502 lines (exact).
- §3.5: numa.hpp:15/18/22/32/36/41/45/48/50/52; numa.cpp raw syscalls (`SYS_mbind` :140, `SYS_move_pages`
  :158, no libnuma); ling :321/337; ds4 `interleave_nodes` :592.
- §3.6: direct_file.cpp:188/:320 pin sites, F_NOCACHE :309-311, `SAGUARO_IO_THREADS` :61-64 (default 4/16),
  NO_BUFFERING+OVERLAPPED :167; maya's copy unused in the main tree (only tests/platform/direct_file_async.cpp
  builds it — grep clean) and ple_reader.cpp QFN-only; ds4 refusal registry :88-123; ling DirectGgufReader
  :377/`calibrate_chunk` :436/`read_span` :458/buffered fallback :487/Windows-by-design :374/cal-store
  :637+; hy4_spill.hpp:28/50 (O_EXCL)/:55 (unlink); the 4096 constant twice (ds4_os.hpp:82 +
  include/maya/platform/direct_file.hpp:34); the two copies' three-way divergence re-derived by diff.
- §3.7: give_back.hpp:33/50/60/73/82 (+ the `mem_available(std::istream&)` pattern :50); mm3 `ram_avail`
  :42; ds4 :747/:760; strata memory.cpp:155/:229/`total_physical_memory`, :113/`gpu_shared_memory_budget`;
  dedicated.hpp:26; mac_memory.hpp:20/51/66/85; ling probes :99/114/136/164; host_limits.hpp:24/29/41;
  commit.hpp:31 (+ RegGetValueW/advapi32 runtime-loaded :34-38); gfx12_platform_defaults.hpp:10.
- §3.8: metal_repack.py:29; window.cpp `repack_pid_running` :549 + `kill(pid, 0)` :560 +
  `SAGUARO_METAL_IGNORE_REPACK` :548/:657/:659 + `.preparing.lock` :555; maya_nightly.py:53/195/344;
  test_nightly.py:234-237 (live-pid refused / dead-pid takeover); profiles.py:186-210 (`_lock`, msvcrt
  :198, flock :206); bench/hy4/run.py:29; conversation_file.cpp:351-353; session_log.cpp:686; saguaro.py:4448.
- §3.9: fatal_trace.hpp:22/34 + "all six mains" (generate.cpp, ds4/hy4/mm3_main.cpp, ik2/ling_main.cu —
  six includes confirmed); env_switch.hpp:11/25; env_report.hpp:24; saguaro_env.hpp:10; idle_gate.hpp:22/
  54-63; mm3_os.hpp:28/89/104; ds4_os.hpp:257/273/283/264/390; hy4's own skip (hy4_model.cu:12784-12786,
  `_fseeki64`/`fseeko` pair).
- §4/§6/§7: metal main.cpp:7 + serve.cpp:14 (the `../../include/maya` path hack); stubs.cpp:107-112 (the
  strata platform includes); pool_affinity_test WIN32/Linux split engines/qfn/CMakeLists.txt:2538/2542;
  mm3_os.hpp:25 (`namespace sys = maya::ds4::os`); all nine §7.1 test registrations at their cited lines
  (root :2035/:671/:378/:2505, qfn :1581/:1701/:1705/:2676/:2673, host_limits qfn :478-480) + the two test
  source files exist; §7.2's +76/+~119 vs scratch/gpuless-ci.md.

## Tests run

None. The plan names no test modules and its terms are "No builds, no GPU runs" / "Commit the doc only" —
there is nothing executable in a docs-only diff to test. Verification was reading/grepping the tree at HEAD
(the grounding method above), not execution. No GPU was touched: no CUDA/HIP binary, no engine, no
nvidia-smi.

## GPU tests left to the manager (the doc's §7.3, D-platform.md:407-420)

Carried for the implementation phase, the list verified sensible and complete against the design:

1. `platform::vmm` runtime detection on real drivers — CUDA Pascal→Blackwell, ROCm gfx10xx–gfx12xx, with
   and without `hipMemCreate`: the five deleted CMake probes' replacements must answer correctly per card.
2. The five migrated pin engines (ds4/hy4/ik2/mm3/ling) under real load — elastic K/V growth, park/unpark,
   the SSD expert tier: the 306 `cudaHost*` conversions must not change VRAM/RAM behaviour per card family.
3. NUMA placement on a real multi-node box (mbind/move_pages/interleave); the DS4 TP peer-VMM (BAR1) path
   on a real pair.
4. Windows: `commit_growth`/DXGI dedicated+shared readings, VirtualLock behaviour, the Windows thread
   ceiling. macOS: F_NOCACHE direct file + mac_memory readings + the Metal engines on the re-pointed headers.
5. Per engine migration step: that engine's parity/card suite + the T1 quick check (`tools/ci/check.sh` +
   `t1.py`) after its switch.

## Open questions

The doc's eight OQs (D-platform.md:435-460) are appropriately scoped for Ken/the 1.4 plan — they are
decision requests (namespace, qfn wiring, hugetlb pool, pool convergence, the Python lock helper, maya-metal,
MSVC, the give-back API), not defects, and each is anchored to a verified fact of the tree. No disposition
needed from this review; they ride with the 1.4 plan.

## Hygiene

- Worktree clean at review start and after this review (only this file added); no code edited; no `cd ..`,
  no stash, no sub-agents; all commands inside the worktree; relative paths only.
- The commit under review: single named-path commit, single author, zero attribution trailers — matching
  the report's account. The report's claim that REPORT/PLAN stay uncommitted (shared exclude :858-859) is
  true; this file is likewise named by the shared exclude (:42) and is committed past it the house way
  (named-path add), per the sibling arch14 reviews' precedent.