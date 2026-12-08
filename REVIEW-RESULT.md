# REVIEW-RESULT-port-strata-mtp-vram (re-review after the fix pass)

VERDICT: **MERGE-WITH-NITS** - the FIX-FIRST blocker H1 is verifiably fixed (the reverted line is back to
base verbatim and the whole generate.cpp diff against the base is now pure additions, zero deleted lines);
the port itself is sound, the switch is default OFF and the OFF path is byte-identical by construction; L1's
cheap part is fixed (the wiring harness is tracked and reproducible). M1 stays with the manager's card run
(the previous review itself framed it "not a merge blocker on its own"), L2/L3 stay as disclosed. The new
findings are nits: four files lack the trailing newline their upstream siblings carry, and the REPORT's
order sentence about `--split-skip-if-fits` is backwards (the code's actual order is coherent).

Reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (8 commits: the port's 206ee7a9e /
44059a8d9 / 9fdc3ead8 / 71e69596d, the first review e15a6a4eb, the fix pass c0ed5d4e6 / 1e9ec1df6, and
FIX-REPORT b33f075c0) against PLAN-port-strata-mtp-vram.md, REPORT-port-strata-mtp-vram.md and
FIX-REPORT.md. Read-only review; the only file written is this one. Relative paths only; no GPU of any kind
run here.

## The previous cycle's findings, re-checked at HEAD

**H1 (HIGH, the blocker) - FIXED, verified independently (c0ed5d4e6).** `elastic_idle_fast_seconds()`
(engines/qfn/src/program/generate.cpp:300-305) is byte-for-byte identical to base ec20e9978 - the
non-positive fallback is `return s > 0.0 ? s : 0.0;` again (:304), matching the function's comment (:299,
"0 or below: off, the timer alone") and docs/SETTINGS.md:2286. I re-derived the FIX-REPORT's key claim
myself: `git diff ec20e9978..HEAD -- engines/qfn/src/program/generate.cpp` is +60/-0 - the only `^-` line
in the whole file diff is the `--- a/` header, so no other undisclosed deletion rode into 44059a8d9. And
the "nothing was written against the 2.0 fallback" claim holds: the only reference in tools/ is
tools/test_repeatable_switches.py:50's classification of SAGUARO_ELASTIC_IDLE_FAST_S ("inert: SAGUARO_ELASTIC_IDLE
is forced off"), which says nothing about the fallback value.

**M1 (MEDIUM) - no code change, carried to the manager, soundly.** The facts still hold at HEAD: the plan
lowers `o.prefill_chunk` at generate.cpp:4769, but on the serve path the lend scan re-assigns
`o.prefill_chunk` at generate.cpp:10461 under the bound `o.prefill_auto ? auto_ceiling : o.prefill_chunk`
(generate.cpp:9866, `auto_ceiling` from `o.prefill_auto_max`/`o.max_context` at :9285) - so in exactly the
auto-prefill tight-card case the lowered chunk is re-computed away (the reserve raise at :4772 still shrinks
the expert cache, which indirectly constrains the scan). The explicit-chunk branch is consistent (the scan
starts at `o.prefill_chunk` and only halves, generate.cpp:10344-10347, and the plan never lowers an
explicit chunk). The FIX-REPORT's decision not to touch `o.prefill_auto_max` without card evidence matches
the previous review's own framing and the port's disclosure discipline; the verification is folded into the
manager's per-class check/ab list below. Not a merge blocker.

**L1 (LOW) - FIXED (the cheap part), verified (1e9ec1df6).** The harness
scratch/port-strata-mtp-vram/build/plan_block_check.cpp is tracked (force-added past .gitignore:22's
`scratch/`, the house way). I rebuilt it from the tracked source (zero warnings) and ran it: rc 0, 7/7
cases, the note lines on stderr with the FIX-REPORT's figures (roomy card 700 -> 1259 MiB and nothing
moved; explicit 1024 + 4 slots kept; tight 6000 MiB lowers batch 8 -> 2 with the drafter kept; 4000 MiB
with an explicit chunk drops the drafter and never touches the chunk; the 3000 user reserve wins silently;
spec < 2 stays out at 700; the missing pack reads 0 and the 512/128K plan still runs at 1388). The mirrored
block (plan_block_check.cpp:32-60) is verbatim the wiring's (generate.cpp:4747-4773) with the opts stubbed.
The residual stands as the FIX-REPORT states it plainly: a mirror with a stubbed `device_free_bytes`, not a
CMake member - the real compile of generate.cpp is owed by the manager's card build.

**L2 (LOW) / L3 (LOW) - no change, as disclosed.** The raised reserve (generate.cpp:4772) leaves
`o.vram_reserve_given` false, so #496's small-card lowering (generate.cpp:7705-7715) can still pull it down
and the WDDM/ROCm floors (generate.cpp:7575-7583, 7612-7632) can raise it - REPORT open question 3; the
manager reads both arms' "expert cache auto:" lines with it in mind. Version stays at the base (1.3.5-dev);
the 1.3.6 CHANGELOG line is owed at the merge (release process owns it).

## New findings from this pass

No HIGH, no MEDIUM. Nits and observations:

**N1. The four new files lack a trailing newline.** engines/qfn/include/strata/core/mtp_reserve.hpp (last
byte `e`), engines/qfn/tests/core/mtp_reserve_test.cpp (`}`),
scratch/port-strata-mtp-vram/build/plan_block_check.cpp (`}`), scratch/port-strata-mtp-vram/run.sh (`i`) -
while BOTH upstream files they port from end with a newline (`git show
a97fe55c7:engine/src/q4lite/q4_mtp_reserve.hpp` / `...q4_mtp_reserve_test.cpp`), and the house has flagged
this exact class before (the bl48 review's nit on ds4_pipe_sched.hpp / ds4_pipe_sched_test.cpp). Cosmetic;
one `printf '\n'`-style fix each if the manager wants them.

**N2. REPORT-port-strata-mtp-vram.md:92-93 states the order backwards.** The bullet says "the plan runs
AFTER `--split-skip-if-fits` ... and BEFORE the split auto search". The code is the other way round: the
plan block (generate.cpp:4747) runs BEFORE the `--split-skip-if-fits` check (generate.cpp:5149, whose
`held_back` at :5167 reads `o.vram_reserve_mib + 1000 + 96`), which runs before the split auto search's
`stage_room` (generate.cpp:5541, reading the reserve at :5549 beside the fixed `kDrafterMib = 1000` at
:5490). The substance the bullet cares about is right - the fixed `+1000+96` estimate stays, and
`stage_room` reads the raised reserve - and the actual order is the coherent one (both sites read the
plan's value), so this is a wording error in the report, not a code issue.

**N3. REPORT-port-strata-mtp-vram.md:117's line ref.** "present at the base HEAD:561" - the pre-existing
`"strata: pack/full/experts.bin absent ..."` STATUS line is at engines/qfn/CMakeLists.txt:556 in base
ec20e9978 and at :561 in the port's HEAD (shifted by the port's own +5 lines at :494-498). The substance
(pre-existing, untouched by this port, the tree gate does not flag it - my `rename_upstream.py --check
engines/qfn` re-run: CHECK OK, 830 files) is correct.

**O1 (observation, no action).** The plan block reads the free memory of the CURRENT device - device 0, or
SAGUARO_PRIMARY_DEVICE's if set (generate.cpp:4374) - via `strata::core::device_free_bytes()`
(:4748; engines/qfn/include/strata/core/expert_cache.hpp:79, engines/qfn/src/core/expert_cache.cpp:31).
Under a multi-GPU layer split the drafter lands on the last stage's device (generate.cpp:6663), but the
ladder is computed from the primary's headroom. Since the block runs before any allocation on any card (the
weight arena's cudaMalloc at generate.cpp:4776-4777 is the first), every card's free memory at that point
is about equally the whole card, so this is a fair approximation; the switch is default OFF and the
WDDM/ROCm floors can still correct the reserve. Noted so the manager reads the multi-GPU card lines with
it in mind.

## The brief's checkpoints, and their status

- **Correctness bugs.** None found. The header is a faithful port of upstream a97fe55c7: I re-recovered the
  commit from this repo's own object DB (`git show a97fe55c7` matches the coder's recovered
  scratch/port-strata-mtp-vram/a97fe55c7.diff byte-for-byte past the commit-message header) and diffed the
  upstream header against the port under the disclosed renames - the arena formula (140 + 0.4323/chunk-token
  above 256 + 0.001374/context-token above 8192), the constants (457 / 350 / 0.07 / 300 / 143 / the 1000
  floor / 3300 + 0.72 + 350 resident), the ladder order (slots, then chunk, then drafter; the tier rule and
  the 1.5-GiB rule kept, the tier input hardwired false) and every note text are upstream's; the only deltas
  are the disclosed `q4_`-prefix/namespace rename, `inline constexpr` for the header variables, and the
  comment/argv-name adaptations (batch slots, --prefill, --vram-reserve-mib). The unit test is upstream's
  with the renames. The wiring checks out: the `o.spec >= 2` gate (:4747) matches the engine's own MTP gate
  (:6652-6654 clears `o.mtp` and says "--mtp is ignored without --spec T" when spec < 2); `o.mtp.clear()`
  is the drafter's off-switch because every downstream site re-checks it (:6651, :6668, :6366, :5202,
  :5222); `apply_repeatable` runs at :3976, before the block's `repeatable()` read (:315); `o.max_context`
  is assigned only at parse (:3214); `prefill_chunk_given` is set only at the `--prefill` parse (:3352) and
  stays false on the engine-chosen-chunk paths (:3638, :3673-3674, :3987), which is the correct semantics;
  the pack-size scan zeroes `file_b` on any error (:4761), matching upstream's `fec` path; the reserve apply
  clamps to INT_MAX (:4772) and the plan's floor keeps it >= 1000 whenever the drafter stays.
- **Feature OFF = byte-identical.** With SAGUARO_MTP_VRAM_RESERVE off, `mtp_reserve_plan_env()`
  (generate.cpp:313-320) returns false and the plan block (:4747-4773) never runs; the env read is
  side-effect-free; the header adds only inline/constexpr definitions; `--repeatable` forces it off (:315,
  classified "forced off" in tools/test_repeatable_switches.py:62). The ONE statement added to an ungated
  path is the `o.prefill_chunk_given = !o.prefill_auto;` store at :3352, whose field is read only inside
  the gated block - a store to a local struct, no behavioural change. And after the H1 revert the
  whole-file generate.cpp diff is pure additions (+60/-0), so no existing line's semantics moved anywhere.
- **Locks / threads / stdout interleaving.** The block runs single-threaded in main, before the weight
  arena (the first allocation) and before any worker thread; it takes no lock; its only output is one
  `std::fprintf` per note line to **stderr** (generate.cpp:4768) - no stdout write, no partial-line risk.
  `mtp_reserve_plan_env`'s function-local static is a thread-safe magic static and is called only from
  main's thread. The card script's driver runs the engine as its own child with stderr straight to the
  per-arm log file (scratch/port-strata-mtp-vram/run.sh:259-263) - an unread PIPE would hide the note lines
  and could block the engine; the script avoids that correctly. Nothing found.
- **Generated file (serve/qfn_engine.py) changed only via source + generator.** Not engaged: the diff
  touches no file under serve/ (0 files), `tools/saguaro/extract_qfn_engine.py` does not exist in this tree
  (deleted by 3b064de7d), and serve/qfn_engine.py:2 states "This file is the source: edit it directly."
  The report's claim holds.
- **Tests that really exercise the change.** `mtp_reserve_test` (engines/qfn/tests/core/mtp_reserve_test.cpp,
  registered engines/qfn/CMakeLists.txt:494-498 beside vram_policy_test's block) exercises the header's
  formulae and all eight ladder cases - committed, ctest-registered, passing here (below). The wiring is
  exercised by the now-tracked mirror harness (7 cases, reproducible from the repo - the L1 fix) and by the
  manager's card script; generate.cpp itself compiles only with a CUDA/HIP toolkit (none on this box), so
  the real compile of the wiring stays owed by the manager's first card build - disclosed in both reports.
- **No paths outside the repo, no secrets.** Grepped the whole diff: the only absolute paths are the allowed
  venv interpreter in the card script (scratch/port-strata-mtp-vram/run.sh:113, `/opt/llm/saguaro/.venv/bin/python`,
  with a python3 fallback) and prose in the reports describing the off-limits source paths they did NOT read.
  No keys/tokens/passwords, no URLs. The card script reads the manager-supplied CONFIG read-only, writes
  only under OUT, and kills only its own child engine (run.sh:335-350); builds and test-target builds run
  under nice -n 19.
- **Commit hygiene.** Eight commits in range; each touches only its named paths (per-commit stats checked,
  including the two fix commits: c0ed5d4e6 = generate.cpp only, 1e9ec1df6 = the harness only); no
  Co-Authored-By / Claude-Session / Assisted-by trailers on any commit (`git log --format=%(trailers)`
  empty for all eight); PLAN-port-strata-mtp-vram.md stays uncommitted; the REPORT / FIX-REPORT / run.sh /
  harness are force-added past the shared info/exclude and .gitignore:22's `scratch/`, the house way;
  VERSION / CHANGELOG.md / saguaro.py / serve/ / tools/saguaro/ untouched by the diff.

## Tests I ran here (CPU-only, nice -n 19, one at a time; no GPU of any kind)

- `plan_block_check` (the tracked wiring harness): `g++ -std=c++20 -O2 -Wall -Wextra
  -Iengines/qfn/include` - zero warnings, **rc 0, 7/7 cases**, the six note lines on stderr as designed
  (figures match FIX-REPORT; the user-reserve-wins and spec < 2 cases correctly print no note).
- `mtp_reserve_test`, the committed path: fresh `cmake -S engines/qfn -B scratch/review2/cmake
  -DSAGUARO_BUILD_TESTS=ON` (rc 0) + `cmake --build --target mtp_reserve_test` (rc 0, zero warnings) +
  `ctest -R ^mtp_reserve_test$`: **1/1 Passed** (test #27). Standalone cross-check
  (`g++ -std=c++20 -O2 -Wall -Wextra`): zero warnings, **rc 0**, `ok (1024/128K 1645 MiB, 512/128K 1388,
  256/128K 1259, 256/8K 1090)` - the report's figures exactly.
- `tools/test_repeatable_switches.py`: **5 OK** (the new switch's "forced off" classification stands; the
  H1 revert removed no env read).
- `tools/test_settings_doc.py`: **5 OK** (the new row and its ENGINE_CHECKED entry stand).
- `tools/saguaro/rename_upstream.py --check engines/qfn`: **CHECK OK** (830 files, nothing to rename). The
  whole-tree gate was not re-run - the fix pass adds no engine identifier (the only newly tracked file is
  the scratch harness, and the H1 revert restored a base line); the directory gate covers the change.
- Upstream-artifact authenticity: `git cat-file -t a97fe55c7` = commit, and the freshly generated diff
  matches the coder's recovered scratch/port-strata-mtp-vram/a97fe55c7.diff past the message header.
- The pre-existing CMakeLists STATUS line verified untouched (base :556 -> HEAD :561, shifted only by the
  port's +5 lines).

## GPU tests left to the manager (none run here)

Per the plan's 12-07 rule, via the card script `scratch/port-strata-mtp-vram/run.sh`
(build -> test -> check -> ab; `dry` prints first), per host class, printing exactness (bit-identical / KL)
and speed on vs off to grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md. The REPORT's and FIX-REPORT's
lists, which I confirm are complete and consistent with the change:

- **T4 sm_75 (CUDA): APPLIES** - `BACKEND=cuda ARCH=75`; `test` + `check` + `ab` on the production MTP
  config (`--gpus 0`). POS evidence = a config that used to fail with "MTP init: ... out of memory" now
  starting (read the note lines).
- **RX 9070 XT gfx1201 (HIP): APPLIES** - `BACKEND=hip ARCH=gfx1201`; `test` (the tests-OFF sub-build
  reconfigured with `-DSAGUARO_BUILD_TESTS=ON`) + `check` + `ab`.
- **P40 sm_61 (CUDA): APPLIES** to a single-P40 QFN build - `BACKEND=cuda ARCH=61` (needs a CUDA 12.x
  toolkit); `test` + `check` + `ab`. The tight-card ladder is the P40's everyday shape - expect the note
  lines to fire.
- **Mac Metal: NOT APPLICABLE for grading** - the Metal project builds the same generate.cpp
  (engines/qfn/metal/CMakeLists.txt:131), so the block compiles there, but the fleet's Macs run the Metal
  window engine's own MTP draft layer, not this CUDA/HIP start path.
- **Owed by any class's first build:** the real nvcc/hipcc compile of generate.cpp (no toolkit on this box -
  the block's verbatim host compile, the tracked harness and `mtp_reserve_test` are the gates here). The H1
  revert needs nothing beyond this compile: it restores a base line verbatim.
- **M1 verification on every class's `check`/`ab`:** confirm the on arm's "prefill chunk N -> M" note line
  (generate.cpp:4768) matches the chunk the engine actually logs - the serve auto path re-assigns
  `o.prefill_chunk` at :10461 under `auto_ceiling` (:9285/:9866) - and if they diverge, decide with the
  numbers in hand whether the plan block should also lower `o.prefill_auto_max` (the scan's true ceiling).
- **L2 reading on every `check`/`ab`:** read both arms' "expert cache auto:" lines - the raised reserve
  (:4772) can still be lowered by #496's small-card path (:7705-7715) or raised by the WDDM/ROCm floors
  (:7575-7583, :7612-7632) before the cache sizes.
- **O1 reading:** on a multi-GPU split config, remember the plan read the primary device's free memory, not
  the last stage's (where the drafter lands).

## Boundary / compliance notes for this review

Read-only apart from writing and committing this file; nothing outside the worktree read, listed or written
(the upstream commit and the source report were taken from this repo's own git objects, already recovered by
the coder into scratch/); relative paths only (plus the allowed venv python); temp outputs and logs under
scratch/review2/ (gitignored, untracked); no GPU run, no engine run, no nvidia-smi; no sub-agents; the only
commit made is this review file; no code was edited.