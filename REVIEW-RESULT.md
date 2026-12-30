MERGE-WITH-NITS

# ds4-layer-split-145 - review 3: the re-review's findings answered (c6ca4af098 F1-test, db533519a7 F2-nit-1, fc83a39b64 F2-nit-3, ec1517dc34 FIX-REPORT)

This review re-reads `git diff 853c20868b3eed83b3133604e1fcac678071b178..HEAD` (19 files, +1981/-336: the four step
commits 05114c84f9 / ca838f514a / bc29d73e0a / 78a888d938, the report 170173c4c2, the first review's three fixes
ba09b2d7c2 / e676fdea4b / 997f5a45e0 and its FIX-REPORT 40d60744f5, the re-review 65daf181d6, and this session's
three fixes c6ca4af098 / db533519a7 / fc83a39b64 with its FIX-REPORT ec1517dc34) against PLAN-ds4-layer-split-145.md,
REPORT-ds4-layer-split-145.md and FIX-REPORT.md, and re-executes every gate the plan names, CPU-only, with no GPU of
any kind (no CUDA/HIP test binary, no engine run, no nvidia-smi/rocm-smi load). The steps 1-4 diffs and the report
were read in full by the two previous reviews (in history at e8dc59cdd3 and 65daf181d6); this session's fresh
scrutiny is on the four newest commits, on the re-verification of the F1/F2/F4 fixes at HEAD, and on the gates.

**Verdict: MERGE-WITH-NITS.** The re-review's one FIX-FIRST ground - F1-test, the F1 remedy's required test skipped
silently - is resolved: the test exists, it is real (verified below, the pin-inference log is in scratch/), and it
passes on the committed tree. F2-nit-1 and F2-nit-3 are fixed and correct; F2-nit-2, F3 and F5 stand with the
reasons both reviews accepted. Every plan item is done on a commit. Every gate is green - each count exactly the
report's. One new nit of my own (NIT-1 below, cosmetic): the seat's load lines still speak one card where a split now
runs. Nothing here is FIX-FIRST and nothing needs a manager action to proceed; the two owed card runs are listed.

---

## The previous FIX-FIRST ground is resolved - F1-test

**The test** (`models/ds4/tests/ds4_giveway_test.cpp`, commit c6ca4af098): `test_multi_card_regions()` (:517, called
from main at :641) on the fake-engine harness the remedy named. It writes a made-up pack (:345, ds4_pack_test's
shape: six layers, KV sources at 1 and 3, the indexer's keys, the Engram's tail, the DSpark blocks), describes it
over two cards with unequal rooms (8 against 24 GiB - exec's rule cuts, the test takes the split as it comes:
contiguous, covering, a layer each card at least, pinned at :537-545), binds the seat over the fake, and drives a
row's parts (real buffers of each part's own bytes, host memory standing in for the cards' regions - the seat only
computes pointers, nothing dereferences) through prefill's attach -> `regions()` -> `seq_attach()` (:575-592).
`pin_attached()` (:413) pins every pointer against the part it belongs to at the offset within that part, with the
expectations taken from the shared parts (describe_host's placement LayerRanges, state_layout's offsets), not from
`regions()`'s own arithmetic: each layer's `h.win`/`h.c_kv`/`h.c_score` against ITS card's rings part
(host_state_multi's per-card shape - the F1 bug consumed one rings part and read the second card's rings as the
first kv), the state's part order (rings a card, the sources' kv rows, the index keys, the Engram's tail, - drafter
on - the blocks' rings last, :425-429 against `host_state_multi`'s emission `models/ds4/ds4_pack.hpp:518-550`), the
`h.ckv`/`h.ik` parts on the card running each source layer with the part's dev pinned to it (:466-487), the tail
the host part's own base (:489-493), and - with SAGUARO_DS4_HOST_DRAFT on - `h.dwin` the first card's blocks' rings
(:495-505). bind()'s `Options::split` is pinned to the placement's per-card layer counts and `tp == 1` on the same
path (:566-572). Run twice: the drafter off and on.

**The pin is real** - verified, not taken on trust: the coder's pin-inference experiment (scratch/fix3-pinfer.log,
re-read here) shows the test failing 17 checks with `regions()` reverted to the pre-F1 shape - the win pointers of
every layer past the first card, then ckv, ik, tail and dwin each off by one part - and green again restored
(scratch/fix3-giveway2.log; `ds4_runtime.cpp` byte-identical to the committed F1 fix after the restore, git diff
empty). I re-ran the module on the committed tree: `ds4_giveway_test` ok - the give-way's five tests unchanged and
passing, the new test green (scratch/review3-giveway.log). The fake's new serve paths (load/host_layout/seq_attach/
feed/host_settle/fed) are additive - every method the give-way's tests rely on refusing still refuses, and the
12-28 rule that a test removes every folder and file it makes is honoured on every path (the pack dir under
`temp_directory_path()` is removed before and after, and on each early return).

With this, the F1 (HIGH) remedy of the first review is complete in both parts: the code (`models/ds4/ds4_runtime.cpp:72-114`,
re-verified correct at HEAD below) and the test. The seat's multi-card path - the first chat of the owed two-card
run - is no longer shipped untested.

## The nit fixes verified (file:line)

**F2-nit-1** (`src/ds4/ds4_model.cu`, commit db533519a7): the peer test's two 16 KiB buffers now come from
`mem_route::routed_cudaMalloc` (:5393-5396, after each side's `cudaSetDevice`, so the ledger's device figure is the
side's) and go back through `mem_route::routed_cudaFree` (:5427-5428). The functions exist with these signatures
(`src/ds4/ds4_mem_route.hpp:253`, `:272`) and the file includes the header (:14); the pattern matches its cited
model (`engines/qfn/src/core/peer_experts.cpp:65`). The enable/test/fallback logic is untouched.

**F2-nit-3** (`src/ds4/ds4_model.cu`, commit fc83a39b64): the peer block saves the entry device on the way in
(:5357-5358, `cudaGetDevice`) and restores it on the way out (:5456) - the file's own save/restore idiom. The
in-block refusal ("has no link", :5448-5450) returns from the load itself, where the device state is the failed
load's to leave - disclosed in the commit message, correct.

**F2-nit-2 - left standing, agreed.** The failed-test path disables peer access both ways including where enabling
returned `cudaErrorPeerAccessAlreadyEnabled` (`:5430-5434`) - verbatim the tree's reference shape
(`peer_experts.cpp:167-168`). The FIX-REPORT's reason stands: tracking which direction this block enabled and
disabling only those would diverge the ds4 site from the reference for a case that cannot fire on today's host path
(this load is the only peer-access user of a trunk pair); if a second user lands, both sites change together.

**F3 / F5 - stand, agreed** (the re-review classified them "not a finding" / "cleanup not a fix"; the FIX-REPORT
leaves them with those reasons).

## The earlier fixes re-verified at HEAD (not taken on trust)

- **F1** (`models/ds4/ds4_runtime.cpp:72-114`): `multi_card` (:75) is exactly `describe_host`'s condition for
  emitting `host_state_multi` (`ds4_pack.hpp:635`, `cards.size() > 1`); the `while (... name == "rings")`
  collection (:78-82) matches the emission (one rings part a card, first in the list, each with its contiguous
  `LayerRange`, `ds4_pack.hpp:518-528`); the per-layer offset `lay.win_at[i] - lay.win_at[card's first layer]`
  (:95-101) is right against the per-layer ring sizing (`ds4_pack.hpp:508-517`); a layer on no collected rings part
  refuses by name (:93-94); the single-card branch (:107-114) is byte-for-byte the base's; the part consumption
  after the rings realigns on `at` (:115-125). The new test pins it pointer by pointer (above).
- **F2** (`src/ds4/ds4_model.cu:5352-5457`): `cudaDeviceCanAccessPeer` both ways (:5368-5370), enable both ways
  treating `cudaErrorPeerAccessAlreadyEnabled` as success (:5371-5382), a 16 KiB data test each direction with
  `memcmp` (:5397-5426), `HostBounceComm` where enabling refuses or the test fails (:5439), the 0-byte probe over
  the built Comm (:5446-5451). The loop skips `a == b` (:5363), so a one-card load builds no Comm and runs no peer
  code - feature OFF untouched.
- **F4** (`models/ds4/ds4_pack.hpp:585`): `pl.layout = "single"` before the ok check; the two refusal returns
  (:588-592, :596-600) print "single" where the base printed it; the success path overwrites at :637.

## Feature OFF (one card) unchanged - checked

`regions()`'s single-card branch is the base's code (`ds4_runtime.cpp:107-114`); the peer block is inside the
`a != b` crossing loop, never entered on one card (`ds4_model.cu:5363`); `forward_serial`'s hand-off block runs
only when `l.dev != cur` (`ds4_model.cu:26492`) - one card never crosses; `describe_host`'s one-card figures are
unchanged (verified in the first review, re-confirmed at `ds4_pack.hpp:600-609`, `:635-637`); the engine's
`host_state` single-GPU refusal stands ("the caller's state: one GPU so far", `ds4_model.cu:4647-4651` - the
combined refusal split so a plain split is allowed, ERNIE still refused by name); `CMakeLists.txt:1681-1685`'s
`SAGUARO_EXEC_CUDA=1` rides `maya-ds4`, which exists only under `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`
(`CMakeLists.txt:1623`) - a CPU build has neither and never compiles the engine, as the comment says. No new lock:
the new test's prefill path holds `engine_mu` (non-reentrant `std::mutex`) once, and the fake's `seq_attach` never
calls back into the seat - no nested acquire. No generated file touched (`serve/qfn_engine.py` is not in the diff).
No paths outside the repo and no secrets in the diff; the tests' temp packs stay under `TMPDIR` (scratch/tmp for
every run here).

## NIT-1 (new, this review): the seat's load lines still speak one card where a split now runs

`models/ds4/ds4_runtime.cpp:366-369` prints "[ds4] on the model host: one card, ..." unconditionally at the load,
and the planned/loaded line at :323-332 prices against `placement->devices[0]` (:324) without naming the card.
Before this branch multi-card was refused, so "one card" was accurate; now a two-card split run prints it while
running a split - inaccurate to an operator watching the owed two-card run. Cosmetic only: a log line, no
behaviour, no figure the plan prices; the single-card path (the feature OFF) is correct unchanged there; the plan
does not require the line's change, and step 1's doc records it as the base's shape (`docs/design/DS4-LAYER-SPLIT.md:126`).
The report's owed-limitations section discloses the give-way limitation (`REPORT-ds4-layer-split-145.md:195-206`)
but not these two lines. A nit, not a finding: fix when the seat's per-card figures are lifted (the same owed work
as the give-way), or in any follow-up that touches the load lines.

---

## Plan conformance

Every numbered item the PLAN requires, each done on a commit. (PLAN-ds4-layer-split-145.md's own binding note at
:12-14 - judge the begun step 3, finish and commit it, then step 4 and the report - is satisfied: step 3 committed
bc29d73e0a, step 4 78a888d938, the report 170173c4c2.)

| item (PLAN-ds4-layer-split-145.md) | state |
|---|---|
| 1. the old engine's split + the seat's 2+ cards written down with file:line (`:4`) | done - `05114c84f9`, `docs/design/DS4-LAYER-SPLIT.md` (read in full by the first review; not re-derived here) |
| 2. the placement from the shared parts: the family's per-layer costs, exec's rule cuts, `--layer-split` the same, any number of cards (`:5`) | done - `ca838f514a` (exec's `split_by_costs` `choose.hpp:232`, the family's `host_layer_costs` `ds4_pack.hpp:460`, the per-card placement `describe_host`, `Options::split`); the seat's consumption repaired by F1 `ba09b2d7c2` and pinned by the F1-test `c6ca4af098` (above) |
| 3. the hand-off through exec's Comm, what it lacks added once with a test, the replaced engine code deleted in the same commit, maya-ds4 still builds and runs (`:6`) | done - `bc29d73e0a` (`Comm::move` `comm.hpp:125`, carried by `PeerComm`/`HostBounceComm` `comm_impl.hpp:190`/:264, `comm_test.cpp`'s 218 checks; `forward_serial`'s bounce copies deleted in the same commit, `ds4_model.cu:26498-26514`); the peer access the Comm's contract requires added by F2 `e676fdea4b` (+ nits `db533519a7`, `fc83a39b64`); the CUDA build verified here (below) |
| 4. fake-card tests 1/2/3/4 cards, borders, unequal, grow-on-one-card, give-way-on-one-card; ctest, serve.test_ds4_host, CUDA build of saguaro-model + maya-ds4, HIP syntax, tools/check_env_ban.py (`:7-8`) | done - `78a888d938` (`ds4_pack_test`'s 1/2/3/4-card splits and borders, `conv_arena_test`'s grow/give-way on one card of the split, serve lifts the refusal with the test pinning both halves); every gate re-run here green (table below) |
| nothing keyed on a card's name; no four-card lockstep planned (`:9`) | done - D-069 clean: no card-product-name decision in any code diff (scanned; the only "T4" strings are the docs' references to the target box's topology, `ref/RULES.md:3`); the owed runs name a two-card split, no lockstep |
| one commit per step; the report: old lines before/after (DELETED vs MOVED), what of MAP step 4 is left, card runs owed (`:10`) | done - four step commits; `170173c4c2` (verified in full by the first review; the DELETED/MOVED lists re-confirmed against the diff here) |
| the report's own owed-limitation disclosure (the seat's give-way answers the first card only) | done and accepted - `REPORT-ds4-layer-split-145.md:195-206`; the plan's give-way/grow scenarios are pinned where the mechanism lives (`conv_arena_test`), and lifting the seat's give-way is owed with the per-card engine book, not part of the layer split. Both previous reviews accepted it; I agree |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 checked instead
(the rule at `:4` - build only the touched targets at most 6 jobs nice, the changed-files HIP check never the full
sweep, the report says what a card run must show: all three honoured here and in the report's "Card runs owed";
`:7`'s switch rule read with the plan's own step-4 lift of the refusal, the plan being the binding document;
the 12-28 additions - no new env read (`check_env_ban` rc 0, the count the base's), the new test removes every
folder it makes on every path, the REPORT/REVIEW-RESULT/FIX-REPORT named-path commit pattern is this task's
standing trio pattern, disclosed below) and the brief's D-069; tools/review_lint.py run on this file (below).

---

## Gates re-run here (all CPU-only; no GPU of any kind)

Each C++ module run one at a time; every count matches the report's and both previous reviews' exactly.

| gate | result here |
|---|---|
| `ds4_giveway_test` (rebuilt over the committed tree) | ok - the give-way's five tests and the new multi-card test (scratch/review3-giveway.log) |
| `exec_choose_test` | 1754 checks OK (scratch/review3-choose.log) |
| `exec_comm_test` | 218 checks OK (scratch/review3-comm.log) |
| `ds4_pack_test` | 3469 checks, 0 failed (scratch/review3-ds4_pack_test.log) |
| `conv_arena_test` | 245 checks OK (scratch/review3-conv_arena_test.log) |
| `serve.test_ds4_host` (venv python, unittest) | 23 tests OK, 2 skips (no built `saguaro-model-toy`) - as the report (scratch/review3-serve_ds4_host.log) |
| `tools/check_env_ban.py` | rc 0 - 3194 reads, all in the allowlist (2347 pairs) - the report's figure exactly (scratch/review3-check_env_ban.log) |
| `ctest` (scratch/build-step2, -j4, nice) | 292/292 pass, 0 failed, rc 0, 500 s - the FIX-REPORT's disclosed `host_loop_test` timing flake did not recur (scratch/review3-ctest.log) |
| CUDA build of the changed targets | the four changed TUs' objects deleted first (`ds4_model.cu.o`, `ds4_runtime.cpp.o`, both `register.cpp.o` - the two that include the F4-edited `ds4_pack.hpp`), then `maya-ds4` + `saguaro-model` under the existing `scratch/build-cuda` configure (nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `nice`, `SAGUARO_HOST_DS4=ON`): rc 0, all four compiled fresh, **zero** warnings or errors in the whole log, both programs linked (`saguaro-ds4` 59 MB, `saguaro-model` 147 MB) (scratch/review3-cuda-build.log) |
| HIP syntax, the changed files | the existing `scratch/hip-syntax/configure` database (755 entries; the configure ran once with the sanctioned toolchains - rocm-7.1-syntax, gfx1201, the ggml pin - and its full sweep was stopped at the database's writing; the commits since touch no build config, so it is reused, not reconfigured; its full sweep is the integration's) and the tool's own `-fsyntax-only` conversion (`tools/hip_syntax_check.py`'s `entry_command`), over the two changed compiled TUs with a HIP part - `src/ds4/ds4_model.cu` and `models/ds4/ds4_runtime.cpp`: 2/2 rc 0 (scratch/review3-hip-changed.log, helper scratch/review3-hip-changed.py). The changed headers (`ds4_pack.hpp`, `choose.hpp`, `comm.hpp`, `comm_impl.hpp`, `ds4_model.hpp`) are reached through those TUs. Files with no HIP part, stated plainly: the test modules `ds4_giveway_test.cpp`, `ds4_pack_test.cpp`, `choose_test.cpp`, `comm_test.cpp`, `conv_arena_test.cpp` (CPU-only; the configure runs `MAYA_BUILD_TESTS=OFF`, no database entries), the serve files `serve/families/ds4.py`, `serve/test_ds4_host.py` (Python), `docs/design/DS4-LAYER-SPLIT.md` (prose), `CMakeLists.txt` (build config - its effect rides the compiled TUs, verified in both builds) |

`TMPDIR` pointed at `scratch/tmp` for every module so the tests' temp packs stayed in the worktree.

## GPU tests left to the manager (none run here, by the brief)

1. **The two-card split run** (the report's "Card runs owed" 1): the hand-off under load and the ring's staging.
   It must show the split over the two cards' rooms, the four rows (h, pre, topk, cand) crossing each boundary
   through the pair's Comm (the Peer copy on the P2P-capable 0-1 pair, the pinned ring where there is none), and
   decode of one chat then two (`ref/RULES.md:3`'s measure). It exercises the F1 fix at the first conversation
   attach and the F2 fix at the first hand-off; with the new CPU test over `regions()`/`attach()`, a regression in
   the seat's multi-card path is now also caught without a card - but the run itself remains owed (the real
   engine's streams, the hand-off's actual traffic).
2. **The old program's `--tp 1` multi-card run** (the report's 2): `forward_serial`'s hand-off rides the Comm there
   too (no `host_state`, the load's own rule or `SAGUARO_DS4_SPLIT`).
3. The full HIP sweep (the database's 755 entries) and the full integration builds - the integration runs those
   once; not owed to this review.

(A 3- and 4-card layer split can be run the same way; no four-card run in lockstep is to be planned -
`PLAN-ds4-layer-split-145.md:9`.)

## Disclosures

- REVIEW-RESULT.md is the only file written and committed here (named path; it is tracked per the standing pattern
  for this task's PLAN/REPORT/REVIEW-RESULT trio - PLAN-ds4-layer-split-145.md untracked in the shared git-dir's
  exclude, the other three committed by the task's sessions by named path; ref/RULES.md's 12-28 "never committed"
  rule is handled the way the previous reviews disclosed it: the manager's merge drops the committed trio). No code
  edited, no other file committed. No BLOCKED.md: the previous FIX-FIRST ground was coder-fixable and is fixed; my
  one nit (NIT-1) is cosmetic and needs no manager action.
- Every log, the build outputs and the HIP helper are under `./scratch/` (`review3-test-build.log`,
  `review3-giveway.log`, `review3-choose.log`, `review3-comm.log`, `review3-ds4_pack_test.log`,
  `review3-conv_arena_test.log`, `review3-serve_ds4_host.log`, `review3-check_env_ban.log`, `review3-ctest.log`,
  `review3-cuda-build.log`, `review3-hip-changed.log`, `review3-hip-changed.py`). The test modules ran from the
  coder's `scratch/build-step2` after rebuilding all five over the committed tree; the CUDA build recompiled the
  four changed TUs in the coder's `scratch/build-cuda` (objects deleted first, the configure reused).
- Relative paths only; no `cd` out of the worktree (the two `cd` for the builds stayed inside `scratch/`); no
  `git stash`; no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; `git add` by named path only,
  never `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed (the manager's job).
- No GPU of any kind touched: the CUDA build and the HIP check compile only - no GPU test binary, no engine run, no
  nvidia-smi/rocm-smi load.