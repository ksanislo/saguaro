# FIX-REPORT-port-strata-mtp-vram

Response to REVIEW-RESULT-port-strata-mtp-vram.md (verdict FIX-FIRST, one blocker) against the port branch
(base ec20e9978, reviewed at e15a6a4eb). Two fix commits, then this report:

- `c0ed5d4e6` - H1 (the blocker): the unrelated `elastic_idle_fast_seconds()` fallback reverted.
- `1e9ec1df6` - L1: the wiring harness tracked, so the wiring check is reproducible from the repo.

M1, L2, L3: no code change, reasons below. Everything here is CPU-only in this worktree; no GPU of any kind
was run (no CUDA/HIP test binaries, no engine, no nvidia-smi); relative paths only (plus the allowed
`/opt/llm/saguaro/.venv/bin/python` for the two tools tests); temp output under `scratch/`.

## Findings -> what was changed or why not

### H1 (HIGH, the FIX-FIRST blocker) - FIXED, commit c0ed5d4e6

**Finding:** the wiring commit 44059a8d9 carried an undisclosed, unrelated behaviour change in
`elastic_idle_fast_seconds()` (engines/qfn/src/program/generate.cpp:304): the base's non-positive fallback
`s > 0.0 ? s : 0.0` became `s > 0.0 ? s : 2.0`. It contradicted the function's own comment
(generate.cpp:299, "0 or below: off, the timer alone") and docs/SETTINGS.md:2286 ("`0`: off, the timer
alone"), changed behaviour unconditionally (with SAGUARO_MTP_VRAM_RESERVE off too, breaking the
feature-OFF byte-identical rule), and belonged to no part of the MTP VRAM reserve.

**Changed:** the review's preferred fix - revert. generate.cpp:304 is back to `return s > 0.0 ? s : 0.0;`,
the base line verbatim. Reverting rather than disclosing + updating the comment and the doc row: the change
was unrelated scope creep that "looks like an accidental edit" (the review), and the two statements of
intent (the comment, the doc) were right all along, so the code is what gets corrected. No doc or comment
edit is needed; both already say what the restored code does.

**Verified:** `elastic_idle_fast_seconds()` now matches base ec20e9978 byte-for-byte; the whole-file diff
of generate.cpp against the base is now pure additions (the include, `prefill_chunk_given`,
`mtp_reserve_plan_env`, the plan block) - zero deleted lines remain anywhere in the file, so no other
undisclosed deletion rode in with 44059a8d9 (checked with `git diff ec20e9978..HEAD` over the file before
the fix: exactly one `-` line, the H1 line). Grepped: no test, tool or doc asserts the 2.0 fallback, so
nothing else had been written against it. The revert is one token on a restored base line; generate.cpp
compiles only with a CUDA/HIP toolkit (none on this box), so the real compile stays owed by the manager's
first card build (listed below) - the host-side risk of this fix is nil.

### M1 (MEDIUM) - NO code change; the manager's card-run action, as the review frames it

**Finding:** the ladder's "smaller chunk" step (generate.cpp:4769) is re-computed away on the
`--prefill auto` serve path: the lend scan walks the fixed auto list / `biggest_chunk(auto_ceiling, ...)`
under the bound `o.prefill_auto ? auto_ceiling : o.prefill_chunk` (generate.cpp:9866, with
`auto_ceiling` from `o.prefill_auto_max`/`o.max_context` at generate.cpp:9285) and re-assigns
`o.prefill_chunk` (generate.cpp:10461), so the chunk the plan lowered is overwritten in exactly the case
(auto prefill, tight card) where the plan lowers one. The plan's reserve raise (generate.cpp:4772) does
shrink the expert cache, which indirectly constrains the scan, so the net effect may still be a smaller
chunk - but by a different mechanism than the report describes, and the card script's note line
(generate.cpp:4768) can diverge from the chunk the engine actually logs.

**Why not changed here:** the review marks M1 "not a merge blocker on its own" and assigns the action to
the manager's card run: "confirm the note line matches the engine's real chunk, or reconsider whether the
chunk step should also lower `o.prefill_auto_max` (the scan's true ceiling)." Both options are behaviour
decisions on the serve path that cannot be validated on this box (no toolkit, no card): lowering
`o.prefill_auto_max` from the plan block would move the auto scan's ceiling for every auto start on the ON
arm with no card evidence behind it - against the port's own disclosure discipline (the plan's rule: prove
with the repo's exact tests; the card script is the manager's gate). The explicit-chunk branch is already
consistent (the scan starts at `o.prefill_chunk` and only halves; the plan never lowers an explicit
chunk), so there is nothing cheaply and safely fixable without the card reading.

**What the manager does with it** (folded into the GPU list below): on every class's `check`/`ab`, read the
on arm's "prefill chunk N -> M" note line beside the engine's own chunk log; if they diverge and the chunk
step must take effect on the auto path, the follow-up is for the plan block to also lower
`o.prefill_auto_max` (the scan's true ceiling) - the manager's call, with the card numbers in hand.

### L1 (LOW) - FIXED (the cheap part), commit 1e9ec1df6

**Finding:** the generate.cpp wiring has no committed, reproducible test: `mtp_reserve_test` exercises only
the header's formulae and ladder; the wiring block was exercised only by an uncommitted scratch harness
(`scratch/port-strata-mtp-vram/build/plan_block_check.cpp`, "not in the tree, cannot be re-run from the
repo") and by the manager's GPU card script.

**Changed:** the harness source is now tracked - force-added past `.gitignore`'s `scratch/` line, the house
way `run.sh` was added (both are scratch artifacts of this task; the binary, logs and cmake trees around it
stay untracked). One warning cleanup went with it: `main`'s unused `argc` left unnamed, so
`-Wall -Wextra` is clean (the mirrored block itself, `run_plan`, is untouched - the H1 revert landed in
`elastic_idle_fast_seconds`, outside the block). The re-run command is in the commit message and below.

**Verified here:** rebuilt from the tracked source (zero warnings) and ran: rc 0, all seven cases pass -
roomy card raises the reserve 700 -> 1259 MiB and moves nothing (token path stays 0); explicit chunk 1024 +
4 slots kept with the (1024, 131072, 4) reserve; tight 6000 MiB lowers the slots 8 -> 2 with the drafter
kept; 4000 MiB with an explicit chunk drops the drafter and never touches the chunk; a larger user reserve
of 3000 wins; spec < 2 stays out at the default 700; a missing pack reads size 0 and the plan still runs.

**What this does NOT fix, stated plainly (the review's point stands):** the harness is a mirror with stubbed
opts and a stubbed `device_free_bytes`, not registered in CMake - the wiring is still not compiled or
verified on this box, and the only real compile of generate.cpp is owed by the manager's card build (below).
What changed is that the off-card check is now reproducible from the repo instead of living only in a
working copy:

    g++ -std=c++20 -O2 -Wall -Wextra -Iengines/qfn/include \
        scratch/port-strata-mtp-vram/build/plan_block_check.cpp \
        -o scratch/port-strata-mtp-vram/build/plan_block_check \
      && ./scratch/port-strata-mtp-vram/build/plan_block_check

### L2 (LOW) - NO change; a note for the manager's card reading, as the review frames it

**Finding:** the plan's raised reserve (`o.vram_reserve_mib`, generate.cpp:4772) leaves
`o.vram_reserve_given` false, so #496's small-card lowering (generate.cpp:7705-7715) can still pull the
reserve back down on a 6 GB card, and the WDDM/ROCm floors (generate.cpp:7575-7583, 7612-7632) can raise
it. The review: "Not a new bug" - noted so the manager reads the card script's cache lines with it in
mind; the REPORT already discloses it as open question 3.

**Why not changed:** setting `o.vram_reserve_given` from the plan would freeze the computed reserve against
both the #496 lowering and the floors - a real behaviour change on tight cards (the P40's everyday shape)
that cannot be validated here and was not asked for. The interaction stays as disclosed; the manager reads
both arms' "expert cache auto:" lines on `check`/`ab` with it in mind (folded into the GPU list below).

### L3 (LOW) - NO action, as the review states

Version stays at the base (1.3.5-dev): the release process owns it, target 1.3.6, and the CHANGELOG line is
owed at the merge (the REPORT's open question 5). Nothing in this fix pass changes that.

## Tests run here (CPU-only, nice -n 19, one at a time; no GPU)

- `plan_block_check` harness: rebuilt from the tracked source (zero warnings, `-Wall -Wextra`) and run -
  rc 0, 7/7 cases (figures in the L1 section above).
- `mtp_reserve_test` (the port's committed gate) via the review's configured build
  (`scratch/review_build/cmake`): `ctest -R ^mtp_reserve_test$` - **1/1 Passed** (test #27).
- `tools.test_repeatable_switches`: **5 OK** (the H1 revert removed no env read - the
  SAGUARO_ELASTIC_IDLE_FAST_S read and its classification are untouched; the MTP switch row stands).
- `tools/test_settings_doc.py`: **5 OK** (the fix touches no doc row; SAGUARO_MTP_VRAM_RESERVE's row and
  its ENGINE_CHECKED entry stand).
- Not re-run: `rename_upstream.py --check` (the review ran it CHECK OK over engines/qfn and the whole tree;
  this fix pass adds no engine identifier - the only newly tracked file is the scratch harness, outside
  engines/qfn).

## GPU tests left to the manager (none run here)

Per the plan's 12-07 rule, via the card script `scratch/port-strata-mtp-vram/run.sh`
(build -> test -> check -> ab; `dry` prints first), per host class, printing exactness (bit-identical / KL)
and speed on vs off to grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md:

- **T4 sm_75 (CUDA): APPLIES** - `BACKEND=cuda ARCH=75`; `test` + `check` + `ab` on the production MTP
  config (`--gpus 0`). POS evidence = a config that used to fail with "MTP init: ... out of memory" now
  starting (read the note lines).
- **RX 9070 XT gfx1201 (HIP): APPLIES** - `BACKEND=hip ARCH=gfx1201`; `test` (the tests-OFF sub-build
  reconfigured with `-DSAGUARO_BUILD_TESTS=ON`) + `check` + `ab`.
- **P40 sm_61 (CUDA): APPLIES** to a single-P40 QFN build - `BACKEND=cuda ARCH=61` (needs a CUDA 12.x
  toolkit); `test` + `check` + `ab`. The tight-card ladder is the P40's everyday shape.
- **Mac Metal: NOT APPLICABLE for grading** - the Metal project builds the same generate.cpp (so the block
  compiles) but the fleet's Macs run the Metal window engine's own MTP draft layer, not this CUDA/HIP start
  path.
- **Owed by any class's first build:** the real nvcc/hipcc compile of generate.cpp (no toolkit on this box -
  the block's verbatim host compile, the tracked harness and `mtp_reserve_test` are the gates here). The H1
  revert needs no card test of its own beyond this compile: it restores a base line verbatim, and the
  feature-OFF arm's byte-identity with the base is restored by construction.
- **M1 verification on every class's `check`/`ab`:** confirm the on arm's "prefill chunk N -> M" note line
  (generate.cpp:4768) matches the chunk the engine actually logs, and read both arms' "expert cache auto:"
  lines (L2) to see what reserve each arm ended with. If the note and the engine diverge on the auto path,
  the follow-up decision (lower `o.prefill_auto_max` from the plan block, or accept the indirect effect)
  is the manager's, with these numbers in hand.

## Boundary / compliance notes for this fix pass

Stayed inside the worktree - nothing outside it read, listed or written (the review's upstream artifacts
were already recovered into scratch/ by the coder); relative paths only, plus the allowed venv python for
the two tools tests; no GPU run, no engine run, no nvidia-smi; no sub-agents; scratch build/run outputs
under `scratch/`; named-path commits (`git add` of the changed file only, never `git add -A`), no
Co-Authored-By / Claude-Session / Assisted-by lines; PLAN-port-strata-mtp-vram.md, REPORT-port-strata-mtp-vram.md
and REVIEW-RESULT.md untouched by this pass (this file is new; the H1 fix touched generate.cpp only, the L1
fix added the harness source only).