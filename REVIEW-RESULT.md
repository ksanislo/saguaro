FIX-FIRST

# ds4-layer-split-145 - re-review of the fixes (ba09b2d7c2 F1, e676fdea4b F2, 997f5a45e0 F4, 40d60744f5 FIX-REPORT)

This review re-reads `git diff 853c20868b3eed83b3133604e1fcac678071b178..HEAD` against PLAN-ds4-layer-split-145.md,
REPORT-ds4-layer-split-145.md and FIX-REPORT.md, and re-executes every gate the plan names, CPU-only, with no GPU of
any kind (no CUDA/HIP test binary, no engine run, no nvidia-smi/rocm-smi load). The four step commits
(05114c84f9 / ca838f514a / bc29d73e0a / 78a888d938) and the report (170173c4c2) were read in full by the previous
review (in history at e8dc59cdd3); this session's fresh scrutiny is on the three fix commits and the FIX-REPORT.

**Verdict: FIX-FIRST**, on one ground - the previous review's F1 remedy required a test and the fix commit added
none, while FIX-REPORT.md claims "All findings from REVIEW-RESULT.md have been addressed" without disclosing the
omission. The F1, F2 and F4 code fixes are each correct (verified below, file:line), every plan item is done on a
commit, and every gate is green - this is not a correctness finding and not a plan-conformance finding. It is the
one required part of a FIX-FIRST remedy that was skipped silently. It is coder-fixable here (the fake-engine harness
already exists), so no BLOCKED.md.

---

## Findings, by severity

### F1-test - FIX-FIRST: the F1 remedy's required test is missing; the seat's multi-card path ships untested

The previous review's F1 (HIGH) remedy was two-part: fix `regions()` **and** "Add a test that wires a 2-card spec
through `regions()`/`attach()` (a fake engine suffices - the pointers and the part order are what the bug turns on)."
The fix commit ba09b2d7c2 changes only `models/ds4/ds4_runtime.cpp` (+41/-5) - the code. No test was added, in that
commit or any of the three. FIX-REPORT.md's F1 section describes only the code change and its "Tests run" section
lists the pre-existing modules, none of which exercises the fix; its summary line "All findings from REVIEW-RESULT.md
have been addressed" does not disclose that the test half of the remedy was not done.

No existing test wires a multi-card spec through the seat (verified):
- `models/ds4/tests/ds4_giveway_test.cpp:105` sets `cfg.devices = {0}` - the only seat test with a device list, and
  it is single-card. It compiles `ds4_runtime.cpp` over a fake `maya::ds4::Model`, so the harness the remedy asked for
  already exists; it is one multi-card case away.
- `models/ds4/tests/ds4_pack_test.cpp` checks `describe_host`'s emitted parts (it pins the per-card `rings` parts and
  the kv/ik order) but never calls the seat's `Impl::regions` (`models/ds4/ds4_runtime.cpp:57`) or `attach`.
- `host_state_multi` (`models/ds4/ds4_pack.hpp:491`) is pinned only at the emitter; its consumer (`regions()`) is not
  pinned at all for the split shape.

Why this is FIX-FIRST and not a nit: the F1 fix is the repair to a HIGH-severity, live-path bug - the first chat of
the manager's owed two-card run attaches through `regions()` (`models/ds4/ds4_runtime.cpp:379`/`:427`/`:139` call
`attach`), and the engine takes the seat's pointers as they come. The remedy's own words say the test is what pins
"the pointers and the part order ... what the bug turns on." Shipping that repair with zero test coverage, after a
review already caught it broken once, is the exact "reviewer passed a fix that skipped required items" case the
brief's binding note (Ken 12-15) and tools/review_lint.py's R24 exist to stop. The code is correct by my inspection
(below), so the fix is one test away from done.

**Fix (coder's, here):** add the test the previous remedy named - a fake-engine case (ds4_giveway_test's harness
suffices) that builds a 2-card `describe_host` spec, drives a row's parts through `regions()`/`attach()`, and pins
each layer's `h.win`/`h.c_kv`/`h.c_score` against ITS card's rings part at the offset within that part, plus the
`h.ckv`/`h.ik`/tail/drafter parts in `host_state_multi`'s order (the part-ordering is what the original bug turned
on). No manager action, no missing tool: the harness is in-tree.

### F2-nit-1 - NIT: the F2 peer test allocates with raw `cudaMalloc`, not the routed allocator the pattern it copies uses

`src/ds4/ds4_model.cu:5386` (and `:5387`) test-copy buffers come from `cudaMalloc`. The fix's stated model,
`engines/qfn/src/core/peer_experts.cpp`, allocates its `p2p_copies_data` buffers with
`strata::mem_route::routed_cudaMalloc` (`peer_experts.cpp:65`), and the ds4 engine tracks its own allocations through
the MEM-1 ledger (`src/ds4/ds4_model.cu:14` includes `ds4_mem_route.hpp`; `:1660` `mem_route::track_alloc`). The two
16 KiB test buffers are transient and freed at `:5419-5420`, so nothing leaks and the ledger's figures are unaffected
in practice - but the fix does not follow the pattern it cites. Cosmetic; the enable/test/fallback logic is right.

### F2-nit-2 - NIT: on a failed test the fix disables peer access that may have been enabled by another component

`src/ds4/ds4_model.cu:5424-5425` disables peer access both ways when the data test fails, including when enabling
returned `cudaErrorPeerAccessAlreadyEnabled` (treated as success at `:5370`/`:5375`) - i.e. access another component
had already enabled. This is verbatim the tree's established shape (`peer_experts.cpp:167-168` disables both ways on
a failed `p2p_copies_data` regardless of who enabled it), so the fix is consistent with the reference; noted only
because on a box where two paths share a pair it would strip the other's access. On the ds4 host path the only
peer-access user of a trunk pair is this load, so it does not fire today.

### F2-nit-3 - NIT: the peer-test block leaves the current device on the last pair's `dev_b`

The block ends with `cudaSetDevice(dev_b)` (`src/ds4/ds4_model.cu:5420`, `:5425`) and does not restore the entry
device (peer_experts wraps its switches in an `On` RAII guard, `peer_experts.cpp:45-48`). Harmless here: every later
device operation in the load sets its own device first (`dalloc` does `cudaSetDevice(d.id)`, `ds4_model.cu:3341`; the
per-device loops `CK(cudaSetDevice(d.id))` at `:5705`, `:5844`), and the file's convention is set-per-operation. Noted
for the record only.

### F3 / F5 - accepted, left standing (as the previous review recommended)

- F3 (per-card `cache_slots` read, `models/ds4/ds4_pack.hpp:656-661`): a no-op today (host_main describes before it
  assigns `cache_slots`; ds4 defines no `bound_layout`), mirrors `glm_pack.hpp:410-411`. FIX-REPORT leaves it
  standing with that reason - agreed, not a finding.
- F5 (the pipe's per-slot bounce dead for the trunk hand-off): the report disclosed it ("left standing as the pipe
  is"); it costs pinned memory in the pipe path only. FIX-REPORT leaves it standing - agreed, cleanup not a fix.

---

## What the fixes were checked to be (correct, file:line)

**F1 - `regions()` now consumes `host_state_multi`'s per-card shape** (`models/ds4/ds4_runtime.cpp:72-105`). The fix
is correct against the emitter:
- `multi_card` (`:75`, `spec.placement->devices.size() > 1`) is exactly `describe_host`'s condition for emitting
  `host_state_multi` (`models/ds4/ds4_pack.hpp:635`, `cards.size() > 1 ? host_state_multi : host_state`), so the two
  never disagree; the `spec.placement &&` guard falls back to the single-card path safely.
- The `while (at < parts.size() && spec.state[at].name == "rings")` collection (`:78-81`) matches `host_state_multi`'s
  emission: one `rings` part per card, first in the list (`ds4_pack.hpp:527-530`), each with `LayerRange{cb, ce}` of
  that card's contiguous layers (the split is contiguous - `choose_test`'s 1754 checks pin the cuts rising, and
  `describe_host` builds `ranges[i] = LayerRange{prev, end}` from them, `ds4_pack.hpp:620-628`). Advancing `at` past
  all of them realigns the `ckv`/`ik`/tail/drafter consumption that follows (`:107-118`) - this is the part-order
  the original bug got wrong (the old code consumed one rings part and read the second card's rings as the first kv).
- The per-layer offset `win_at[i] - win_at[card's first layer]` (`:93`) is right: a card's rings part is exactly the
  contiguous sum of its layers' rings (`host_layer_costs`/`host_state_multi`'s `ring[il]` = `round256(win)` +
  `2 x round256(comp)` on a source, `ds4_pack.hpp:511-518`, matching `state_layout`'s per-layer `put` order,
  `ds4_pack.hpp:271-274`), so the part's base is the first layer's `win_at`. The compressor offsets
  (`kv_at[i] - win_at[first]`, `score_at[i] - win_at[first]`, `:96-97`) ride the same per-layer win/kv/score layout.
- A layer on no collected rings part refuses by name (`:99-100`, "layer i has no rings part") rather than indexing
  null - defensive, not a crash path. The single-card branch (`:106-113`) is byte-for-byte the base's.

**F2 - peer access enabled and data-tested before the PeerComm** (`src/ds4/ds4_model.cu:5348-5431`). The logic is
right and follows `peer_experts.cpp:154-169`: `cudaDeviceCanAccessPeer` both ways (`:5364-5365`), enable both ways
treating `cudaErrorPeerAccessAlreadyEnabled` as success (`:5369-5376`), a 16 KiB test copy each way with a
`memcmp` (`:5381-5417`), `HostBounceComm` as the kind where enabling refuses or the test arrives wrong (`:5431`),
disable-and-fall-back on a failed test (`:5422-5426`). The 0-byte probe still stands over the built Comm
(`:5434-5438`) - `PeerComm::move` answers true for 0 bytes and `HostBounceComm`'s constructor pins the ring
(`comm_impl.hpp:230-243`), so a ring that would not pin still refuses at the load. Feature OFF is unchanged: the
loop skips `a == b` (`:5358`), so a one-card load builds no Comm and runs no peer code, exactly as the base. The
no-P2P case is unchanged in outcome - `make_comm(Peer, ...)` already fell through to `HostBounceComm`
(`comm_impl.hpp:326-329`), and the fix reaches the same bounce explicitly. The new code is GPU load-time only; it is
compiled here (below) but not run.

**F4 - `Placement::layout` set to "single" before the early returns** (`models/ds4/ds4_pack.hpp:585`). Restores the
base's shape (the base set "single" before the ok check); the two refusal returns (`:588`, `:596`) now print "single"
where they printed "". On the success path `pl.layout` is overwritten at `:637` ("layer-split" / "single"). Correct.

**Feature OFF (one card) byte-identical**: F1's single-card branch is the base's code; F2's peer block is inside the
`a != b` crossing loop, never entered on one card; F4 only touches the refusal path's cosmetic field. `describe_host`'s
one-card figures are unchanged from the base (verified in the previous review, re-confirmed at
`ds4_pack.hpp:600-604`, `:635`, `:637`).

---

## Gates re-run here (all CPU-only; no GPU of any kind)

Each C++ module run one at a time; the counts match the report's and the previous review's exactly.

| gate | result here |
|---|---|
| `serve.test_ds4_host` (venv python) | 23 tests OK, 2 skips (no built `saguaro-model-toy`) - as the report |
| `tools/check_env_ban.py` | rc 0 - 3194 reads, all in the allowlist (2347 pairs) - as the report |
| `exec_choose_test` | 1754 checks OK |
| `exec_comm_test` | 218 checks OK |
| `ds4_pack_test` | 3469 checks, 0 failed (binary current with the F4 header - `ds4_pack_test.cpp.o` newer than `ds4_pack.hpp`) |
| `conv_arena_test` | 245 checks OK |
| `ds4_giveway_test` | ok (rebuilt fresh over the F1 `ds4_runtime.cpp`) |
| `ctest` (scratch/build-step2, -j 4) | 292/292 pass (100%), 0 failed, rc 0, 336 s |
| CUDA build of the changed targets | the three changed TUs' objects deleted first (`ds4_model.cu.o`, `ds4_runtime.cpp.o`, `register.cpp.o` - the two that include the F4-edited `ds4_pack.hpp`), then `maya-ds4` + `saguaro-model` under the existing `scratch/build-cuda` configure (nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `nice`, `SAGUARO_HOST_DS4=ON`, `MAYA_GGML_DIR` the toolchain pin): rc 0, all three TUs compiled fresh, **zero** warnings or errors in the whole log, both programs linked (`saguaro-ds4` 59 MB, `saguaro-model` 147 MB) |
| HIP syntax, the changed files | the existing `scratch/hip-syntax/configure` database (755 entries; the fix commits touch no build config, so it is reused, not reconfigured - its full sweep is the integration's) and the tool's own `-fsyntax-only` conversion, over the two changed compiled TUs with a HIP part - `src/ds4/ds4_model.cu` and `models/ds4/ds4_runtime.cpp`: 2/2 rc 0. The changed headers (`ds4_pack.hpp`, `choose.hpp`, `comm.hpp`, `comm_impl.hpp`) are reached through those TUs (`comm_impl.hpp` a direct include of `ds4_model.cu:19`, the rest via `ds4_pack.hpp`/`ds4_model.hpp`). Files with no HIP part, stated plainly: the test modules `ds4_pack_test.cpp`, `choose_test.cpp`, `comm_test.cpp`, `conv_arena_test.cpp`, `ds4_giveway_test.cpp` (CPU-only; the HIP configure runs `MAYA_BUILD_TESTS=OFF`, no database entries), the serve files `serve/families/ds4.py`, `serve/test_ds4_host.py` (Python), `docs/design/DS4-LAYER-SPLIT.md` (prose), `CMakeLists.txt` (build config - its effect rides the compiled TUs, verified in both builds) |

`TMPDIR` pointed at `scratch/tmp` for every module so the tests' temp packs stayed in the worktree.

## GPU tests left to the manager (none run here, by the brief)

1. **The two-card split run** (the report's "Card runs owed" 1, the previous review's owed run 1): the hand-off under
   load and the ring's staging. This is the run that exercises the F1 fix at the first conversation attach and the F2
   fix at the first hand-off on the P2P-capable 0-1 T4 pair. It is the reason the F1 test matters: with no CPU test
   over `regions()`, this run is currently the only thing that would catch a regression in the seat's multi-card path.
2. **The old program's `--tp 1` multi-card run** (the report's 2): `forward_serial`'s hand-off rides the Comm there
   too (no `host_state`, the load's own rule or `SAGUARO_DS4_SPLIT`).
3. The full HIP sweep (the database's 755 entries) and the full integration builds - the integration runs those once;
   not owed to this review.

---

## Plan conformance

Every numbered item the PLAN requires, and the FIX-REPORT's relation to the previous review's remedy. No PLAN item is
missing; the FIX-FIRST ground is a skipped part of a FIX-FIRST remedy (F1-test above), not a plan item.

| item (PLAN-ds4-layer-split-145.md) | state |
|---|---|
| 1. the old split + the seat's 2+ cards written down with file:line (`:4`) | done - `05114c84f9`, `docs/design/DS4-LAYER-SPLIT.md` (read in full by the previous review; not re-derived here) |
| 2. the placement from the shared parts: family's per-layer costs, exec's rule, `--layer-split` the same, any number of cards (`:5`) | done - `ca838f514a`; the F1 fix (`ba09b2d7c2`) repairs the seat's consumption of the split's state (correct, above) but omits its required test (F1-test) |
| 3. the hand-off through exec's Comm, what it lacks added once with a test, the replaced engine code deleted in the same commit, maya-ds4 still builds and runs (`:6`) | done - `bc29d73e0a`; the F2 fix (`e676fdea4b`) adds the peer access the Comm's contract requires (correct, above; three nits), builds verified here |
| 4. fake-card tests 1/2/3/4 cards, borders, unequal, grow-on-one-card, give-way-on-one-card; ctest, serve.test_ds4_host, CUDA build of saguaro-model + maya-ds4, HIP syntax, check_env_ban (`:7-8`) | done - `78a888d938`; every gate re-run here green (table above). The plan's own test items are all present and pass; the missing F1 test is a fix-remedy item, not a plan item, so no plan row is missing |
| F4 nit fixed (`models/ds4/ds4_pack.hpp:585`) | done - `997f5a45e0` |
| FIX-REPORT.md written | done - `40d60744f5`; but its "All findings ... addressed" line does not disclose the skipped F1 test (F1-test) |
| one commit per step; nothing keyed on a card's name (D-069); no four-card lockstep planned (`:9-10`) | done - four step commits + three fix commits + the report; D-069 clean (no card-product-name decision in any fix diff - the F2 fix reads peer access from `cudaDeviceCanAccessPeer`/`cudaDeviceEnablePeerAccess`, the card only); the owed runs name a two-card split, no lockstep |
| REPORT: old lines before/after (DELETED vs MOVED), what of MAP step 4 is left, card runs owed (`:10`) | done - `170173c4c2` (verified in full by the previous review) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 (rules 1, 4, 5, 6
- build only the touched targets at most 6 jobs, the changed-files HIP check never the full sweep, the report says
what a card run must show) and the 12-28 additions (the env-read rule - `check_env_ban` rc 0 and no new env read in
any fix diff; the test-/tmp-cleanup rule - `TMPDIR=scratch/tmp`, the tests leave nothing behind) and the brief's
D-069 checked instead; tools/review_lint.py run on this file (below). The 12-28 rule that REPORT-/REVIEW-RESULT-/
FIX-REPORT-/PLAN- files are never committed into the branch's tree is handled by the standing pattern for this task's
trio - they sit in the shared git-dir's exclude (`/data/llm/maya/.git/info/exclude`), REVIEW-RESULT.md is committed
here by named path for the record as the previous review and the brief's "until its report is committed" direct, and
the manager's merge drops it (disclosed below).

---

## Disclosures

- REVIEW-RESULT.md is in the shared git-dir's exclude (`/data/llm/maya/.git/info/exclude`) per the standing pattern
  for this task's PLAN/REPORT/REVIEW-RESULT trio; it is already tracked (the previous review committed it by named
  path -f), so this review replaces it by a named-path commit of the same file. No other file was written, edited or
  committed; no code edited. No BLOCKED.md: the one FIX-FIRST ground (F1-test) is coder-fixable in this worktree -
  the fake-engine harness it needs is `models/ds4/tests/ds4_giveway_test.cpp`'s - so it is not a manager action, a
  missing tool or file, or a scope decision.
- Every log and the build outputs are under `./scratch/` (`review2-cuda-build.log`, `review2-hip-changed.log`,
  `review2-ctest.log`, `review2-test-build.log`, `review2-ds4_pack_test.log`, `review2-conv_arena_test.log`,
  `review2-choose.log`, `review2-comm.log`, `review2-giveway.log`, `review2-serve_ds4_host.log`,
  `review2-check_env_ban.log`). The CUDA build recompiled the three changed TUs in the coder's `scratch/build-cuda`
  (objects deleted first, the configure reused); the test modules ran from the coder's `scratch/build-step2` after
  rebuilding `ds4_pack_test`/`ds4_giveway_test` over the F4-edited header and the F1-edited seat (`ds4_giveway_test`
  recompiled `ds4_runtime.cpp.o` fresh); `TMPDIR` pointed at `scratch/tmp`.
- Relative paths only; no `cd` out of the worktree (the one `cd scratch/build-step2` for the test rebuild stayed
  inside it); no `git stash`; no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; `git add` by named
  path only, never `git add -A`; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed (the manager's
  job). No GPU of any kind touched: the CUDA build and the HIP check compile only, no test binary, no engine, no
  nvidia-smi/rocm-smi load.