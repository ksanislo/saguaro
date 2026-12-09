# REVIEW-RESULT ple-auto-hip-lowram: MERGE

Read-only review per REVIEW-BRIEF.md; this file the only write. Verdict first: **MERGE**. No correctness bug, nothing owed; four INFOs, none blocking.

## Scope

`git diff ec20e9978..HEAD` is 341 commits, but the first 339 are the fast-forward onto the plan's own base - `d4762a34c`, which carries the tag `v1.3.5-rc5` and is the tip of `release/1.3.5` (verified: `git tag --contains`, `git branch --contains`; `ec20e9978` is its ancestor, so the branch was a pure fast-forward). That range is the prior rounds' reviewed content at the plan-named base, not this task's (the same scoping the ple-auto-oom and repin-off-batch reviews took). This task's commits, on top of the base, are exactly two:

- `7fcefd954` - the plan-named CPU test: `engines/qfn/src/core/ple_auto_test.cpp`, one hunk, +40/-0, a pure addition (the standing 50 checks byte-for-byte unchanged, verified by the diff).
- `b933c4ee2` - `REPORT-ple-auto-hip-lowram.md`, force-added past the shared `info/exclude` that names `REPORT-*.md` at :911 (verified with `git check-ignore -v --no-index`), the house way.

## The change and its correctness

The plan asked for an audit, a fix only if a RAM consumer were missing, and one test case. The audit's answer (no gap) is borne out by the code, and the test is correct:

- The new block (`ple_auto_test.cpp:345-384`) calls the REAL rule, not a mock: `strata::core::detail::expert_tier_want(false, 0, false, 18*G, G/4, available, ~uint64_t{0}, 4*G)` (`ple_auto_test.cpp:368-370`) matches the signature at `engines/qfn/include/strata/core/expert_source.hpp:130-132` and takes the arena arm (`:134-136`: no resident flag, no budget, no mmap -> `expert_bytes + max_blob`), returning `18.25 GiB` - pinned at `:373-374`. The call's argument order is right (resident_cpu_experts, resident_budget, mmap_experts, expert_bytes, max_blob, physical, commit, headroom); the `4*G` headroom is inert on this arm (used only by the clamp arm `:139`), harmless.
- `pa::decide` (`engines/qfn/include/strata/core/ple_auto.hpp:59-92`): need = 18.25 + 0 (kv) + 4 GiB (kReserveBytes, `host_ram_plan.hpp:30-31`) = 22.25 GiB > 20 GiB available -> room 0 (`ple_auto.hpp:72`) -> table 10.73 GiB > 0 -> direct (`:77`), row cache `clamp(0/8/72, 65536, 2^26)` = 65536 (`:84-86`). The test's four checks (`:376-383`) pin exactly these, and the sum check (table + tier + kv + margin > available) is arithmetically true (35.41 GB > 21.47 GB).
- The figures are the file's own established convention: Qwen4 IQ4_NL = 160,003,584 rows x 72 B = 10.73 GiB, the same numbers the standing oom2 block uses (`ple_auto_test.cpp:146-150`), and the row count matches `strata/kernels/ngram.hpp:48`. (The header comment's "IQ4_NL 90" at `ple_auto.hpp:46` is Flash-Next's 90 B row - the test file itself resolves the two at `:156-158`; base prose, not this task's.)
- The test really exercises the change: the change IS the test (no code changed), and the block drives the production headers' real functions with the rc2 box's figures - the shape the audit walked is now a regression guard.

## The report's citations - spot-verified, all resolve

Checked at HEAD: `generate.cpp:7179` (the auto gate), `:7203` (`expert_tier_want` call), `:7207-7211` (the Metal gate, `pf.tier += ple_auto_window_bytes()` at `:7210`), `:7212` (`pf.kv = committed_kv_bytes`), `:7501` (`arena_src.open`), `:7774-7800` (the `SAGUARO_USE_HIP` UMA cache block), `:10260` (`pin_cache_complement`); `ple_auto.hpp:59-92`; `expert_source.hpp:130-140`; `expert_source.cpp:6391` (`ArenaExpertSource::open`), `:6590-6594` (`PinnedArena` construction), `:4298` (`cudaHostAlloc`), `:4317-4350` (the pageable fallback), `:3938` (`pin_cache_complement`), `:1891` (stage buffer), `:6471` (#633's pre-allocation RAM check); `src/core/pinned.cu:449-509` (the `PinnedArena` ctor + `register_now` -> `pin_register` -> `cudaHostRegister`); `layer.cpp:639` (`kv_host_alloc`), `:3934` (doorbell); `verify.cpp:460-473` (`mapped`, `hipHostMalloc` at `:463`, `host_alloc_guarded` at `:470`); `strata_hip.h:119-131` (the cuda->hip name map); `resident_policy.hpp:41` (`committed_kv_bytes`); `host_ram_plan.hpp:33-35` (the conversation cache counted as nothing); `docs/SETTINGS.md:2142` and `src/mm3/mm3_model.cu:442-447` (the TTM half-RAM fact, both carrying it). The report's central negative claim - the ONLY `hipHostMalloc` outside the hip compat shim in the engine tree is `verify.cpp:463` - re-derived by grep, clean. `eec44daf5` confirmed NOT an ancestor of the base (`git merge-base --is-ancestor`), as the report states.

## The brief's checks

- **Feature OFF unchanged:** nothing but a test changed - CUDA/HIP/Metal behaviour is byte-identical trivially, as the report says. The fast-forward range is the plan's base, released and reviewed at that tip in prior rounds.
- **Locks / threads / stdout:** no code changed; the test is single-threaded, one `printf` of the decision line. Nothing new to interleave or deadlock.
- **Generated file:** `serve/qfn_engine.py` untouched by the task's commits. The rule is moot in this tree anyway: no `engines/qfn/serve/`, no `tools/saguaro/extract_qfn_engine.py` (verified), and `serve/qfn_engine.py:3` states it is its own source ("edit it directly").
- **Tests exercise the change:** yes, above.
- **No outside-repo paths, no secrets:** the diff and the report are clean (the report's path-like strings are in-tree citations and branch names).
- **Hygiene:** both task commits single-author (Ken Sanislo, author and committer), zero attribution trailers (grepped), named-path commits (one file each, verified with `--stat`), the PLAN untracked + ignored, `scratch/` ignored, worktree clean at review start.

## Tests run (CPU only, the plan's module, one at a time; logs under scratch/review-hip/)

- **`ple_auto_test`** rebuilt fresh at HEAD: `g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengines/qfn/include` (g++ 14.2.0) - zero warnings, rc 0; run twice under `CUDA_VISIBLE_DEVICES=` empty, `nice -n 19`: **54 checks passed, rc 0** both times, the new decision line printed verbatim as the report quotes it ("...only 0.00 GiB of room are left (20.00 GiB available, less the 18.25 GiB expert tier, 0.00 GiB of committed K/V and the 4.00 GiB ...): direct, with a 65536-row cache ...").
- **Not run:** `generate.cpp` / `expert_source.cpp` `-fsyntax-only` - neither changed, and both include `<cuda_runtime.h>` whose toolkit lives outside the worktree (the same line the prior ple rounds and the report take). No GPU binary, no engine, no `nvidia-smi`/`rocm-smi`, nothing GPU-side built.

## GPU / hardware tests left to the manager (the report's section 7, verified sensible, carried)

1. **HIP build + binary on a low-RAM AMD box** (the audited shape): stock config - the `--ple-io auto` line counts the arena ("less the 18.25 GiB expert tier"), picks `direct`, the engine starts without an OOM kill; production shape (`--resident-budget-gib 8`) - the decision and the bl30 host-RAM plan line.
2. **TTM witness (speed, optional):** a large auto tier's `hipHostMalloc` against TTM's half-RAM limit; if decode crawls under pressure, the GLM-style registered path (`eec44daf5`'s `tier_registers`, unmerged, GLM engine) is the candidate - a future speed task, not an accounting one.
3. **APU / UMA observation:** on an integrated AMD GPU, the expert cache sized from OS-available-less-desktop-reserve (`generate.cpp:7774-7800`) beside the PLE table.
4. **`ple_auto_test` in the tests-on tree** (ctest) and the auto-ram-vs-auto-direct exactness gate.

## Findings by severity

**FIX-FIRST / blocking:** none.

**Nits:** none owed.

**INFOs:**

1. (INFO, disclosed by the report itself, section 8.2) The audit relied on the two in-tree TTM sources because the memory note `amd-host-memory-rocm` is not in the worktree; both in-tree sources carry the same fact (verified above). If the note carries a different TTM-limit value or a QFN-specific caveat, the audit should be re-read against it - the manager's memory system holds it.
2. (INFO) The report's section 3 row "small buffers ... not counted, but MiB-scale and present on CUDA too; absorbed by the 4 GiB margin" is an argument, not a measurement - the largest of them (the FileExpertSource stage, `expert_source.cpp:1891`) scales with `stage_blob_`, not fixed MiB. It is the base's accounting (unchanged by this task), the margin is the backstop, and the card runs above are the witness; noted only so the argument's strength is on record.
3. (INFO) The report's citation "pinned.cu:450-509" names the file without its directory - it is `engines/qfn/src/core/pinned.cu`; the range covers the `PinnedArena` constructor and the head of `register_now` (`:477+`), which is what the sentence claims. No action.
4. (INFO) The new block's `expert_tier_want` call passes `headroom = 4*G` while the decision passes `o.resident_headroom` (`generate.cpp:7206`) - inert on the arena arm (the headroom feeds only the clamp arm), so the pin is exact for the shape tested; a future block pinning the AUTO arm should pass the headroom the decision would pass.

## Disposition of the report's open questions (section 8)

Q1 (the QFN complement's GLM-style registered path): agreed - a speed task, correctly left out of this plan's scope (no accounting gap); rides with manager item 2. Q2 (the memory note): the manager's call; the in-tree evidence stands on its own (INFO 1). Q3 (`ple-locked-double-count` absent, baseline 50): verified - the branch's baseline is the 50 standing checks (`ple_auto_test.cpp` at the base has 50 `check(` calls, re-derived), and the new block is additive beside it. Q4 (no CHANGELOG line): agreed - no code changed; the audit's record lives in the report and the test block's comment.

## This file

`REVIEW-RESULT.md` is named by the shared `info/exclude` at :42, so it is force-added past it (the house way, the `32457ca2f` / `6ce8c69d3` precedent); it did not exist in this worktree (dropped at `2db60fd41`). Named-path commit of this file only; no attribution lines; nothing else edited or committed.