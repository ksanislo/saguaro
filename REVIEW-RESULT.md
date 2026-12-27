# REVIEW-RESULT-giveway-fence-143

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff b3ab99b709db73bc9c14d9db7960be909267a6eb..HEAD` (3 commits: the fix a2cbe24f10,
tests and the changelog line b2730f7182, the report d5d4e63cd5), against PLAN-giveway-fence-143.md and
REPORT-giveway-fence-143.md. Read-only review; no code edited.

## Plan conformance

| PLAN item | Status |
|---|---|
| 1. Fix bughunt-143 finding 2: a relief that times out (250 ms) keeps its experts cut but never frees their pages | done - commit a2cbe24f10: trimmed-but-undiscarded runs are recorded in complement_held_ with the relief's fence epoch (expert_source.cpp:3614, 3837-3839) and freed by discard_held() on the next relief once the epoch is quiet (3620-3658); verified here: the seven new cases fail on the base tree (test 10 by SIGBUS) and pass at HEAD |
| 2. No reader can ever see freed pages | done - a run is discarded only after its own epoch is quiet (probe wait_quiet(e, 0) at 3633; phase-2 wait 250 ms at 3853-3854) and under complement_mu_ one run at a time (3637-3651; the comment at 3617-3619 states why); release_landed drops only landed ring copies - not readers - gated on !verify and sl.issued (7452-7462); TSan clean, re-verified here (0 warnings, 93 checks) |
| 3. Take-back after a timed-out relief is right | done - take_back_cancel() on every relief (3679); restore_resident re-publishes a held run that fits whole without a file read and leaves the list under the same lock (3985 ff.); the entry is removed before the madvise, so a take-back that re-published the place meanwhile is never discarded under (3639-3643); tests 11 and 12 pin it, both fail at base |
| 4. Byte counts stay true | done - relievable_ram_bytes adds the held bytes once (3576-3594), the relief's due is the held total (3710, recomputed 3843), a freed run leaves the list once (3642-3643), refused bytes are reported, not counted as gave (3653-3655); test 8 pins "the held pages still count as relievable", fails at base |
| 5. Repeated time-outs do not pile up | done - one epoch per relief covers all its new runs (3837-3839), epochs sorted and unique()d in discard_held (3630-3631), a held offset is never re-trimmed (the comment at 3852 states the cycle); test 9 ("three reliefs for the same bytes cut one expert") passes at HEAD, fails at base |
| 6. The same pattern elsewhere in engines/qfn and runtime/ | done - the two reachable instances are fixed and pinned: the prefetch ring (release_landed; test 10b) and ExpertVramEvictable::give_chunks (the residency check now also runs when freeable() > 0, evict_experts.cpp:190; test 2b) - both fail at base; the rest investigated and documented (REPORT:25-30): kvg_ensure read here - same shape, but both failure paths need a device error (generate.cpp:9370, 9384-9388) and the unmap-to-upload window stays quiesced (9290), so the no-change call is sound and disclosed; the K/V host copies and window (layer.cpp:991, 1130 read here) discard immediately, no fence-giveup path; ExpertCache::shrink unmaps VMM chunks, no host-page pattern; runtime/ has no discard_range/MADV_DONTNEED call at all (grepped) |
| 7. Tests that fail without the fix | done - verified here on a base tree (git archive of b3ab99b709 carrying HEAD's two test files): all seven new cases fail - relief_fence tests 8, 9, 10 (SIGBUS, rc -7), 10b, 11, 12 and evict_experts 2b; at HEAD relief_fence_test 93 checks rc 0 and evict_experts_test 44 checks rc 0 |
| 8. CPU only | done - both named modules are CPU tests (relief_fence_test compiles expert_source.cpp against the fake GPU shim, CMakeLists.txt:2930-2943); run here without touching a GPU |

## Verification run here (CPU only, no GPU code run)

- relief_fence_test: 93 checks, rc 0 (scratch/build-143, HEAD). evict_experts_test: PASS, 44 checks, rc 0.
- The fix's absence is proven, not assumed: a base tree (scratch/base-143, b3ab99b709 + HEAD's two test
  files) fails every new case - test 8 (held pages count as relievable), test 9 (pile-up), test 10 (SIGBUS,
  rc -7: the report's "bus error"), test 10b (ring give-back), test 11 (take-back-beside), test 12
  (slow-storm) and evict 2b (the card's table uploaded before the chunk left). Per-case runs via
  scratch/run_base_case.py.
- Thread sanitizer, re-verifying the report's claim (REPORT:35): scratch/tsan143 configured with
  -fsanitize=thread -O1 -g, relief_fence_test built (19/19) and run: rc 0, 0 ThreadSanitizer warnings, 93
  checks passed ("532 reads beside timed-out reliefs and take-backs, none wrong"). The only build note is
  GCC 14's standard -Wtsan system-header notice (atomic_thread_fence is not instrumented) - harmless.
- CUDA build of the changed targets: scratch/cuda143 configured with nvcc 13.1 (-DSAGUARO_ENABLE_CUDA=ON,
  arch 75), `cmake --build scratch/cuda143 --target strata -j 6` (strata_engine + strata, the two targets
  the change touches): green, no warning from any changed file (scratch/cuda143_build.log). Build only.
- HIP: tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 configured once (680 entries); its full sweep was
  stopped after the configure by PID, per the brief. -fsyntax-only rc 0 on the two changed sources
  (core/expert_source.cpp, program/evict_experts.cpp) plus remote_experts.cpp and peer_experts.cpp, which
  re-resolves the report's claim (REPORT:36-37). The changed headers are covered through the includes
  (expert_source.hpp -> reader_fence.hpp; expert_source.cpp -> foresight_swap.hpp). The two test files have
  no HIP part - absent from the compile database, stated as required.
- Locks and threads, read line by line: no nested non-reentrant acquisition anywhere in the new code -
  discard_held takes complement_mu_ per run with the madvise inside it (required: the removal and the
  discard atomic per run, 3617-3619) and the fence waits run without it (3633; 3844 keeps P124e r3 finding
  1); release_landed takes smu_ then the fence's async_mu_, the order request_locked already uses;
  restore_mu_ is only ever taken before complement_mu_, never under it; the take-back worker releases
  tb_mu_ before restore_resident. close() clears complement_held_ after the workers are joined (1558-1562,
  1610), the existing lock-free teardown pattern (1609). stdout: the new messages are single-call fprintf
  lines on stderr and the give-up message keeps its one-line-per-streak gate - no interleaving change.
- GPU tests left to the manager (none run here, per the no-GPU rule): the plan is CPU-only and names the
  two modules above; the report's card-run guidance (REPORT:42-43) is the only GPU-side item: a long prompt
  read beside a growing chat with RAM short should show the "relief waited 250 ms" line, then `available`
  rising at the next relief.

## Findings

No correctness bugs found. The held-run mechanism is sound as designed: the epoch opens after the flips and
before the lock goes (3836-3839), held0 is captured under that same lock, and every other append - trim
phase 1, restore's failure path - happens under it, so the epoch loop covers exactly the runs this relief
added; quietness is monotonic (3617), so waiting the newest epoch covers the held runs' older ones too
(3841-3842 takes the max). The give_chunks guard extension is behaviour-identical on every successful path
(the check runs and passes; the unmap follows as before) and differs only on the failure paths the fix
targets. discard_held's refusal path removes the run before the madvise is confirmed and, if the OS refuses
twice (3647-3650), the pages stay mapped until close() reclaims the arena - bounded, reported (3653-3655),
and the byte accounting stays true (refused is not counted as gave); a deliberate trade against an endless
retry loop. No generated file in the diff (9 files: CHANGELOG.md, the report, 3 headers, 2 sources, 2
tests); no secrets and no paths outside the repo in any added line; no card product-name decision anywhere
(D-069: none touched).

Nits (none blocks merge):

1. The branch is based on b3ab99b709, while the local saguaro/q1-merge-142d has since advanced one commit
   (279b44a03e, the cfg7 config-key pin). That commit touches saguaro.py and serve/model_host.py - no file
   overlap with this diff, so the merge should be clean - but the manager should rebase or merge onto the
   new tip at push time.
2. kvg_ensure (generate.cpp:9285) keeps the old give_chunks shape: a failed device_sync after the cut
   returns false with the mirror cut and the device table stale, and a later gave==0 call unmaps without
   uploading. The report discloses this as unchanged (REPORT:29: "only found device errors that trigger
   it") and the read here supports the call - both failure paths need a device error (9370, 9384-9388),
   after which the engine is degraded anyway, and the window between the unmap (9380) and the upload
   (9384) stays quiesced. Worth revisiting only if a future change makes that path reachable without a
   device error.
3. Pre-existing, not from this diff, noted for the record: fill_loop's failure path releases the slot's
   hold without smu_ (expert_source.cpp:7481-7487 - it drains the stream first, and the slot is never
   marked issued, so it is never used again; the window is a concurrent take()/release_landed() on the
   same slot). The same race class the fix addresses elsewhere, unchanged here; release_landed itself is
   correctly gated (!verify, sl.issued) and keeps the hold on a not-ready or errored query (7457-7460).

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and plans/q1/bughunt-143/REPORT-bughunt-143.md
are not carried by this tree nor its history). D-069 checked against the diff: no card product-name
decision. The brief's own rules verified: one commit per piece (3 commits + the report, no push), CUDA
built only the touched targets, the HIP sweep stopped after its configure.