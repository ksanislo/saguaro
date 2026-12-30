# FIX-REPORT-ds4-layer-split-145 - fixes for the re-review's findings (REVIEW-RESULT.md, 65daf181d6)

This report answers the re-review of the fixes (REVIEW-RESULT.md at 65daf181d6): one FIX-FIRST finding
(F1-test - the F1 remedy's required test was skipped) and three nits (F2-nit-1/2/3). F1-test, F2-nit-1 and
F2-nit-3 are fixed, each on its own commit; F2-nit-2 is left standing, with the reason below. F3 and F5
were accepted by the re-review itself ("agreed, not a finding" / "agreed, cleanup not a fix") and stand
unchanged, as the review recommended. The previous FIX-REPORT's line "All findings from REVIEW-RESULT.md
have been addressed" was itself part of the re-review's ground (it did not disclose the skipped test); this
report replaces it and discloses everything, including the one nit not fixed.

No GPU of any kind was touched here: every build is compile-only, every test CPU-only, no test binary of
the engine, no engine run, no nvidia-smi/rocm-smi load. The GPU runs owed the manager are listed at the end.

## F1-test (FIX-FIRST): the F1 remedy's required test was missing - FIXED

**Finding**: the previous review's F1 (HIGH) remedy was two-part - fix `regions()` (done, ba09b2d7c2) AND
"Add a test that wires a 2-card spec through `regions()`/`attach()` (a fake engine suffices - the pointers
and the part order are what the bug turns on)". The fix commit changed only the code; no test was added, and
the previous FIX-REPORT did not disclose the omission. The seat's multi-card path - the first chat of the
owed two-card run, which attaches through `regions()` and takes the engine's pointers as they come - shipped
untested.

**Fix** (commit c6ca4af098, models/ds4/tests/ds4_giveway_test.cpp - the fake-engine harness the remedy
named): `test_multi_card_regions()` (:517) on the same fake the give-way's five tests use.

- The fake's engine now serves a bind() and a prefill(): `load()` succeeds keeping the Options (:162),
  `host_layout()` answers the layout the test set - the pack's own, which the seat's bind() compares against
  the engine's (:185), `max_context()`/`fed()` answer the test's figures (:171-172), `seq_attach()` records
  the HostState and the arguments it was handed (:176), `feed()`/`host_settle()` answer true (:164, :199).
  Every other method still refuses by name, and the give-way's five tests are untouched (they never bind).
- The test writes a made-up pack (ds4_pack_test's shape: six layers, KV sources at 1 and 3, the indexer's
  keys, the Engram's tail, the DSpark blocks), describes it over two cards with unequal rooms (8 against
  24 GiB - exec's rule cuts, the test takes the split as it comes: contiguous, covering, a layer each card
  at least), binds the seat over the fake, and drives a row's parts (real buffers of each part's own bytes,
  host memory standing in for the cards' regions - the seat only computes pointers, nothing dereferences)
  through prefill's attach -> `regions()` -> `seq_attach()`.
- `pin_attached()` (:413) pins every pointer against the part it belongs to, at the offset within that part,
  with the expectations taken from the shared parts (describe_host's placement, state_layout's offsets), not
  from `regions()`'s own arithmetic: each layer's `h.win` / `h.c_kv` / `h.c_score` against ITS card's rings
  part (host_state_multi's per-card shape - the F1 bug consumed one rings part and read the second card's
  rings as the first kv); the state's part order (rings a card, the sources' kv rows, the index keys, the
  Engram's tail, - drafter on - the blocks' rings last); the `h.ckv` / `h.ik` parts on the card running each
  source layer; the tail the host part's own base with the tokens the seat asked the engine to keep; and -
  with SAGUARO_DS4_HOST_DRAFT on - `h.dwin` the first card's blocks' rings. bind()'s `Options::split` is
  pinned to the placement's per-card layer counts (tp 1) on the same path. Run twice: the drafter off (no
  drafter_rings part, dwin empty) and on (the part last).
- **The pin is real, verified here**: with `regions()` reverted to the pre-F1 shape (one rings part consumed,
  the second card's rings read as the first kv), the test fails 17 checks - the win pointers of every layer
  past the first card, then ckv, ik, tail and dwin each off by one part (scratch/fix3-pinfer.log) - and is
  green again restored (scratch/fix3-giveway2.log). `ds4_runtime.cpp` was left byte-identical to the
  committed F1 fix (git diff empty after the restore).

## F2-nit-1 (NIT): the peer test's buffers were raw cudaMalloc - FIXED

**Finding**: the F2 fix's 16 KiB test buffers came from raw `cudaMalloc` where its stated model,
engines/qfn/src/core/peer_experts.cpp:65, allocates its `p2p_copies_data` buffers with
`strata::mem_route::routed_cudaMalloc`, and this file tracks its own allocations through the MEM-1 ledger.

**Fix** (commit db533519a7, src/ds4/ds4_model.cu): the two test buffers now come from
`mem_route::routed_cudaMalloc` (:5393-5396, after the `cudaSetDevice` of each side, so the ledger's device
figure is the side's) and go back through `mem_route::routed_cudaFree` (:5427-5428, un-record before the raw
free - F2's shape). The ledger's figures are unchanged in practice (the buffers are transient and freed the
same way as before); the fix now follows the pattern it cites. The enable/test/fallback logic is untouched.

## F2-nit-2 (NIT): a failed test disables peer access another component may have enabled - LEFT STANDING

**Finding**: on a failed data test the block disables peer access both ways, including where enabling had
returned `cudaErrorPeerAccessAlreadyEnabled` - access another component had already enabled. The review
notes this is verbatim the tree's established shape (peer_experts.cpp:167-168 disables both ways regardless
of who enabled it), "consistent with the reference", and that on the ds4 host path it does not fire today
(the only peer-access user of a trunk pair is this load).

**Why not fixed**: the review classifies it "noted only" and the current shape is exactly the reference the
fix was told to follow. The only correct remedy - track which direction this block enabled and disable only
those - would make the ds4 site diverge from peer_experts.cpp for a case that cannot fire on today's host
path, adding review surface and a second shape for no behavioural gain. If a second peer-access user of a
trunk pair ever lands, both sites should change together, in one commit. Left standing, disclosed here.

## F2-nit-3 (NIT): the peer block leaves the current device on the last pair's dev_b - FIXED

**Finding**: the block ends with `cudaSetDevice(dev_b)` and does not restore the entry device (peer_experts
wraps its switches in an `On` RAII guard, peer_experts.cpp:45-48). Harmless today (every later device
operation in the load sets its own device first; the file's convention is set-per-operation), but the entry
device is the caller's.

**Fix** (commit fc83a39b64, src/ds4/ds4_model.cu): the block saves the entry device on the way in (:5357-5358)
and restores it on the way out (:5456) - the file's own save/restore idiom (`broken()`'s, :2861-2876). The
in-block refusal ("has no link") returns from the load itself, where the device state is the failed load's
to leave; the normal path leaves the device as it found it.

## F3 / F5 - left standing (the re-review accepted them as such)

- F3 (per-card `cache_slots` read, models/ds4/ds4_pack.hpp): the re-review agrees it is a no-op today and
  "not a finding". Unchanged.
- F5 (the pipe's per-slot bounce dead for the trunk hand-off): the re-review agrees "cleanup not a fix".
  Unchanged.

## Gates re-run here (all CPU-only; no GPU of any kind)

Each C++ module run one at a time; logs under scratch/ (fix3-*.log).

| gate | result here |
|---|---|
| `ds4_giveway_test` (the new test, rebuilt over the committed tree) | ok - the give-way's five tests and the new multi-card test (scratch/fix3-giveway3.log) |
| `ctest` (scratch/build-step2, -j 4) | 292/292 pass (100%), 0 failed, rc 0 (scratch/fix3-ctest2.log) - see the flake note below |
| `tools/check_env_ban.py` | rc 0 - 3194 reads, all in the allowlist (2347 pairs), the review's figure exactly; the new test's setenv/unsetenv of SAGUARO_DS4_HOST_DRAFT is a test's own switch handling (hy4_spec_test's pattern), not a new env read (scratch/fix3-check_env_ban.log) |
| `serve.test_ds4_host` (venv python) | 23 tests OK, 2 skips (no built `saguaro-model-toy`) - as the review (scratch/fix3-serve_ds4_host.log) |
| CUDA build of the changed targets | the changed TU's object (`ds4_model.cu.o`) deleted first, then `maya-ds4` + `saguaro-model` under the existing `scratch/build-cuda` configure (nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `nice`, `SAGUARO_HOST_DS4=ON`) - once per nit commit: rc 0, zero warnings or errors in the whole log, both programs linked (`saguaro-ds4` 59 MB, `saguaro-model` 147 MB; scratch/fix3-cuda-build.log, fix3-cuda-build2.log) |
| HIP syntax, the changed file | `src/ds4/ds4_model.cu` through the existing 755-entry database (`scratch/hip-syntax/configure` reused - the fix commits touch no build config; its full sweep is the integration's) and the tool's own `-fsyntax-only` conversion (tools/hip_syntax_check.py's entry_command): 1/1 rc 0, once per nit commit (scratch/fix3-hip-changed.log, fix3-hip-changed2.log). Files with no HIP part, stated plainly: `models/ds4/tests/ds4_giveway_test.cpp` (CPU-only test; the configure runs `MAYA_BUILD_TESTS=OFF`, the database holds no entry for it - the seat `ds4_runtime.cpp` it compiles over was not changed by this session's fixes) |

**The ctest flake, disclosed**: the first full ctest run (scratch/fix3-ctest.log) failed one test -
`host_loop_test`, 1 check, `app/model_host/tests/host_loop_test.cpp:4697`, the "lone_chunk after a cancel"
read-company interleaving (a 600 ms read hold against a 250 ms company window, real milliseconds). That
test links `saguaro_host saguaro_toy_family maya_gpu_fake` (CMakeLists.txt:3977-3981) - neither of this
session's changed files is in it - and it passed re-run alone on the same binary (scratch/
fix3-host_loop_rerun.log, rc 0). The machine carried a load average of 36-40 during the run; the check is
timing-sensitive under that load. The second full run was 292/292, rc 0. No test was weakened or skipped.

## GPU tests left to the manager (none run here, by the brief)

1. **The two-card split run** (the report's "Card runs owed" 1): the hand-off under load and the ring's
   staging. This is the run that exercises the F1 fix at the first conversation attach and the F2 fix at the
   first hand-off on the P2P-capable 0-1 T4 pair. With the new CPU test over `regions()`/`attach()`, a
   regression in the seat's multi-card path is now also caught without a card - but the run itself remains
   owed (the real engine's streams, the hand-off's actual traffic).
2. **The old program's `--tp 1` multi-card run** (the report's 2): `forward_serial`'s hand-off rides the
   Comm there too (no `host_state`, the load's own rule or `SAGUARO_DS4_SPLIT`).
3. The full HIP sweep (the database's 755 entries) and the full integration builds - the integration runs
   those once; not owed to this fix session.

## Disclosures

- Commits, one per fix, by named path (`git add` never `-A`): c6ca4af098 (F1-test), db533519a7 (F2-nit-1),
  fc83a39b64 (F2-nit-3), and this report's own commit. No Co-Authored-By / Claude-Session / Assisted-by
  lines; nothing pushed (the manager's job).
- FIX-REPORT.md is in the shared git-dir's exclude per the standing pattern for this task's PLAN/REPORT/
  REVIEW-RESULT trio; it is already tracked (the previous fix session committed it by named path), so this
  report replaces it by a named-path commit of the same file, as that one did. The manager's merge drops it.
- No BLOCKED.md: every finding here was coder-fixable in this worktree - the F1-test's fake-engine harness
  was in-tree (ds4_giveway_test), and both fixed nits are a few lines in a file this branch already edits.
- Every log, build output and the pin-verification copy of `ds4_runtime.cpp` are under `./scratch/`
  (fix3-*.log, fix3-ds4_runtime.cpp.f1, fix3-hip-changed.py). Relative paths only; no `cd` out of the
  worktree; no `git stash`; no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; `TMPDIR`
  pointed at `scratch/tmp` for every test so temp packs stayed in the worktree, and the new test removes its
  pack dir after itself (nothing left behind - scratch/tmp empty after the run).
- D-069 clean: no card-product-name decision in any diff here (the nits touch an allocator call and a
  device save/restore; the test names no card). No new env read anywhere (check_env_ban rc 0, the review's
  figure exactly). No test weakened: the fake's new load/host_layout/seq_attach paths are additive - every
  method the give-way's tests rely on refusing still refuses, and their five tests pass unchanged.