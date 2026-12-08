# REVIEW-RESULT-port-strata-mtp-vram

VERDICT: **FIX-FIRST** - one blocker: an undisclosed, unrelated behaviour change in
`elastic_idle_fast_seconds()` (generate.cpp:304) that contradicts its own comment and
docs/SETTINGS.md:2286 and breaks the "feature OFF = byte-identical" rule. The MTP port itself
(header, unit test, wiring, card script, doc/test registration) is sound and thoroughly disclosed;
the blocker is a one-line revert (or disclosure + doc update). One MEDIUM item (the ladder's
"smaller chunk" step is re-computed away on the `--prefill auto` serve path) needs the manager's
card run to confirm, and is not a merge blocker on its own.

Reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (4 commits, 9 files, +990/-2)
against PLAN-port-strata-mtp-vram.md and REPORT-port-strata-mtp-vram.md. Read-only review; the only
file written is this one. Relative paths only; no GPU of any kind run here.

## Findings by severity

### HIGH (fix before merge)

**H1. Undisclosed, unrelated behaviour change in `elastic_idle_fast_seconds()` -
engines/qfn/src/program/generate.cpp:304 (commit 44059a8d9, the wiring commit).**

The base returned `s > 0.0 ? s : 0.0`; the diff changes it to `s > 0.0 ? s : 2.0` (the `-`/`+` pair
sits in the same hunk that adds `mtp_reserve_plan_env()`, generate.cpp:311-319). Consequences:

- It is unrelated to the MTP VRAM reserve (it is the qe1 expert-cache fast wait, SAGUARO_ELASTIC_IDLE_FAST_S)
  and is not mentioned anywhere in REPORT-port-strata-mtp-vram.md - an undisclosed scope creep in the
  wiring commit. It looks like an accidental edit that slipped in beside the new helper.
- It changes behaviour unconditionally, i.e. with SAGUARO_MTP_VRAM_RESERVE off too, so the
  "feature OFF = byte-identical path" rule is violated by this one line.
- It contradicts the function's own comment, generate.cpp:299 ("0 or below: off, the timer alone"),
  and the documented behaviour, docs/SETTINGS.md:2286 ("`0`: off, the timer alone"). A run that sets
  SAGUARO_ELASTIC_IDLE_FAST_S=0 (or negative) to switch the fast wait off now gets a 2.0 s fast wait
  instead.

Fix: revert generate.cpp:304 to `return s > 0.0 ? s : 0.0;` (preferred - it is unrelated to this
port). If the change is in fact intended, it must be disclosed in the report and the comment at
generate.cpp:299 and the docs/SETTINGS.md:2286 row updated to match; as it stands the code and its
two statements of intent disagree.

### MEDIUM (verify on card; not a merge blocker by itself)

**M1. The ladder's "smaller chunk" step does not survive the `--prefill auto` serve path -
engines/qfn/src/program/generate.cpp:4769 vs :10461 / :9866 / :9285.**

The plan block lowers the chunk at generate.cpp:4769 (`o.prefill_chunk = plan_m.chunk`). But on the
serve path the prefill chunk is re-planned after the expert cache is sized:

- generate.cpp:9828 seeds the serve chunk from `o.prefill_chunk`, but
- with `o.prefill_auto` the lend scan (generate.cpp:10343-10356) walks the fixed auto list /
  `biggest_chunk(auto_ceiling, ...)`, and generate.cpp:9866 makes the bound
  `o.prefill_auto ? auto_ceiling : o.prefill_chunk` - i.e. in the auto case the bound is
  `auto_ceiling` (generate.cpp:9285, from `o.prefill_auto_max`/`o.max_context`), NOT the chunk the
  plan just lowered. The scan then re-assigns `o.prefill_chunk = chunk` at generate.cpp:10461.

So in exactly the case the plan lowers a chunk (auto prefill, card tight - an explicit `--prefill`
is never lowered, chunk_explicit=true), the lowered value is re-computed away. The explicit-chunk
branch is consistent (generate.cpp:10344-10347 starts at `o.prefill_chunk` and only halves, and the
plan does not lower an explicit chunk anyway). The plan's reserve raise (generate.cpp:4772) does
shrink the expert cache, which indirectly constrains the scan's chunk, so the net effect may still be
a smaller chunk - but that is a different mechanism than the report describes, and neither the report
nor any committed test shows the chunk step taking effect on the serve path. The card script's note
line ("prefill chunk N -> M", printed at generate.cpp:4773) can therefore diverge from the chunk the
engine actually logs ("prompt chunk N -> M"). Action for the manager's card run: confirm the note
line matches the engine's real chunk, or reconsider whether the chunk step should also lower
`o.prefill_auto_max` (the scan's true ceiling). The committed tests do not cover this (see L1).

### LOW / observations

**L1. The generate.cpp wiring has no committed, reproducible test.** `mtp_reserve_test`
(engines/qfn/tests/core/mtp_reserve_test.cpp, registered engines/qfn/CMakeLists.txt:494-498) exercises
only the header's formulae and ladder. The wiring block is exercised only by (a) an uncommitted
scratch harness `scratch/port-strata-mtp-vram/build/plan_block_check.cpp` (isolated, stubbed opts -
not in the tree, cannot be re-run from the repo) and (b) the manager's GPU card script
(scratch/port-strata-mtp-vram/run.sh check/ab). generate.cpp itself does not compile on this box (no
CUDA/HIP toolkit; the strata target, engines/qfn/CMakeLists.txt), which the report discloses. So the
port's integration is unverified until the manager's card build. Disclosed, but worth stating: the
only committed test covers the header, not the wiring.

**L2. The plan's raised reserve is not protected from #496's small-card lowering.** The plan sets
`o.vram_reserve_mib` (generate.cpp:4772) but leaves `o.vram_reserve_given` false, so the #496
small-card lowering (generate.cpp:7705-7715, gated on `!o.vram_reserve_given`) can still pull the
reserve back down on a 6 GB card, and the WDDM/ROCm floors (generate.cpp:7575-7583, 7612-7632) can
raise it. The report discloses this as open question 3 ("unproven on a card"); noted here only so the
manager reads the card script's cache lines with it in mind. Not a new bug.

**L3. Version stays at the base (1.3.5-dev).** PLAN says "Target 1.3.6"; the report states the version
is owned by the release process and a CHANGELOG line is owed at the merge (open question 5).
Reasonable; no action for this review.

## The brief's checkpoints, and their status

- **Correctness bugs.** Header `mtp_reserve.hpp` is a faithful port of upstream `a97fe55c7`
  (recovered from this repo's own git objects; `scratch/port-strata-mtp-vram/a97fe55c7.diff`): the
  arena formula, the 457/350/0.07/300/143/3300/0.72/350 constants, the ladder order and the note
  texts match, with only the disclosed `q4_`-prefix/namespace rename and `inline constexpr` for the
  header variables. The wiring's field names and call signatures check out (`device_free_bytes()`
  engines/qfn/src/core/expert_cache.cpp:31, `o.pack`/`o.max_context`/`o.mtp`/`o.spec`/`o.batch`/
  `o.vram_reserve_mib` all exist; `strata::program::repeatable()` is set at generate.cpp:3976 before
  the plan block reads it at generate.cpp:4747). Findings: H1 (real bug), M1 (serve-path interaction).
- **Feature OFF = byte-identical.** With SAGUARO_MTP_VRAM_RESERVE unset/off, `mtp_reserve_plan_env()`
  (generate.cpp:311-319) returns false and the plan block (generate.cpp:4747-4773) never runs;
  `o.prefill_chunk`/`o.batch`/`o.mtp`/`o.vram_reserve_mib` are untouched and the new
  `prefill_chunk_given` field (generate.cpp:801, set at :3352) is only read inside the gated block.
  So the MTP feature is correctly inert when off. The ONE exception is H1, which changes behaviour
  regardless of the switch. `--repeatable` forces the plan off (generate.cpp:315) and is classified
  "forced off" in tools/test_repeatable_switches.py:62.
- **Locks / threads / stdout interleaving.** The plan block runs single-threaded, before the weight
  arena (the first allocation) and before any worker threads; it takes no lock and writes one
  `saguaro generate: note:` line per step to **stderr** via a single `std::fprintf` each
  (generate.cpp:4773) - no stdout write, no partial-line interleaving. Nothing found.
- **Generated file (serve/qfn_engine.py) changed only via source + generator.** Not engaged: the diff
  does not touch serve/qfn_engine.py (0 files), and in this tree it is a hand-written source, not a
  generated artefact - tools/saguaro/extract_qfn_engine.py was deleted by 3b064de7d ("QFN:
  serve/qfn_engine.py is the source"), and serve/qfn_engine.py:2 says "This file is the source: edit
  it directly." The report's claim holds.
- **Tests that really exercise the change.** `mtp_reserve_test` (header) is committed and passes - see
  below. The wiring is not covered by a committed test (L1); the card script is the manager's gate.
- **No paths outside the repo, no secrets.** Grepped the whole diff: the only absolute paths are the
  allowed venv interpreter in the card script (scratch/port-strata-mtp-vram/run.sh:113,
  `/opt/llm/saguaro/.venv/bin/python`, with a python3 fallback) and prose in the report describing the
  off-limits source paths it did NOT read. No keys/tokens/passwords. The card script reads the
  manager-supplied CONFIG/model pack and writes only under OUT (disclosed in its header); that is the
  script's job on a card window, not a review boundary violation.
- **Commit hygiene.** Four named-path commits (206ee7a9e header+test+CMake, 44059a8d9 wiring+docs+
  two tool tests, 9fdc3ead8 card script, 71e69596d the report); no `git add -A`, no
  Co-Authored-By/Claude-Session/Assisted-by trailers (checked each), PLAN left uncommitted. The report
  and run.sh are force-added past the shared info/exclude, the house way (both are tracked). H1 is the
  one blemish: an unrelated line rode into 44059a8d9.

## Tests I ran here (CPU-only, nice -n 19, one at a time; no GPU)

- `mtp_reserve_test` standalone (`g++ -std=c++20 -O2 -Wall -Wextra -Iengines/qfn/include`): zero
  warnings, **rc 0**, `ok (1024/128K 1645 MiB, 512/128K 1388, 256/128K 1259, 256/8K 1090)` - matches
  the report's figures.
- The committed path: fresh `cmake -S engines/qfn -B scratch/review_build/cmake
  -DSAGUARO_BUILD_TESTS=ON` (rc 0) + `cmake --build ... --target mtp_reserve_test` (rc 0) +
  `ctest -R ^mtp_reserve_test$`: **1/1 Passed** (test #27) - the CMakeLists registration works.
- `tools.test_repeatable_switches`: **5 OK** (the new SAGUARO_MTP_VRAM_RESERVE read is classified, no
  stale/overlap).
- `tools.test_settings_doc`: **5 OK** (the new name is on the page and in ENGINE_CHECKED).
- `tools/saguaro/rename_upstream.py --check engines/qfn`: **CHECK OK** (830 files, nothing to rename).
  The report's one scoped single-file hit (engines/qfn/CMakeLists.txt's pre-existing
  "strata: pack/full..." STATUS line) is untouched by this port (the CMakeLists diff only adds the
  mtp_reserve_test block).

## GPU tests left to the manager (none run here)

Per the plan's 12-07 rule, the card script `scratch/port-strata-mtp-vram/run.sh`
(build -> test -> check -> ab; `dry` prints first) is the manager's, per host class, printing
exactness (bit-identical / KL) and speed on vs off to grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md.
The report's list, which I confirm is complete and consistent with the change:

- **T4 sm_75 (CUDA): APPLIES** - `BACKEND=cuda ARCH=75`; `test` + `check` + `ab` on the production MTP
  config (`--gpus 0`). POS evidence = a config that used to fail with "MTP init: ... out of memory"
  now starting (read the note lines).
- **RX 9070 XT gfx1201 (HIP): APPLIES** - `BACKEND=hip ARCH=gfx1201`; `test` (tests-OFF sub-build
  reconfigured with `-DSAGUARO_BUILD_TESTS=ON`) + `check` + `ab`.
- **P40 sm_61 (CUDA): APPLIES** to a single-P40 QFN build - `BACKEND=cuda ARCH=61` (needs a CUDA 12.x
  toolkit); `test` + `check` + `ab`. The tight-card ladder is the P40's everyday shape.
- **Mac Metal: NOT APPLICABLE for grading** - the Metal project builds the same generate.cpp (so the
  block compiles) but the fleet's Macs run the Metal window engine's own MTP draft layer, not this
  CUDA/HIP start path.
- Plus, owed by any class's first build: the real nvcc/hipcc compile of generate.cpp (no toolkit on
  this box - the block's verbatim host compile and the unit test are the gates here).

When the manager runs `check`/`ab`, read M1 alongside it: confirm the on arm's "prefill chunk N -> M"
note line matches the chunk the engine actually logs, and (L2) read both arms' "expert cache auto:"
lines to see what reserve each arm ended with.

## Boundary / compliance notes for this review

Read-only apart from writing this file; nothing outside the worktree read, listed or written (the
upstream commit and the source report were taken from this repo's own git objects, already recovered
by the coder into scratch/); relative paths only (plus the allowed venv python); temp build outputs
and logs under scratch/ (gitignored, untracked); no GPU run, no engine run, no nvidia-smi; no
sub-agents; the only commit made is this review file (force-added past the shared info/exclude that
names it, the house way the report and run.sh were added). No code was edited.