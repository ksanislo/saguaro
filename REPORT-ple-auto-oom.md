# REPORT-ple-auto-oom: `--ple-io auto` (1.3.5's default) OOM-killed Qwen4 at start on a 31 GB PC - fixed, CPU-tested

Base: saguaro/release/1.3.5 (b6d39b486, v1.3.5-rc1 + the gate fixes). Branch saguaro/q1-ple-auto-oom, fast-forwarded
from ec20e9978 to the plan's base first (the branch sat on the 1.3.4-back-into-dev merge; the plan names
release/1.3.5 as its base and the `--ple-io auto` code is only there). PLAN-ple-auto-oom.md left uncommitted as the
branch left it (the house's). This report is force-added past the shared info/exclude that names REPORT-*.md
(`git check-ignore -v --no-index` confirms the rule at info/exclude:887 - the house way per the REPORT/REVIEW
precedent; disclosed here, the file never read directly).

## The bug (the plan's evidence, confirmed against the code)

Paul's P40 box (31.25 GiB RAM), the rc1 release gate's served smoke on the STOCK beta config (paul-server.log line
41, quoted in the plan - the log and config files themselves are not in the worktree):

    --ple-io auto: the PLE table is 10.73 GiB and 15.22 GiB of room are left (19.96 GiB available, less the
    0.00 GiB expert tier, 0.74 GiB of committed K/V and the 4.00 GiB the plan keeps beside every consumer): ram

then "PLE table mlock failed (Cannot allocate memory)" / "PLE table loaded (not locked) (--ple-io ram)", and 9 s
later the kernel OOM-killed saguaro-qfn (anon-rss 21.9 GB). 1.3.4's gate passed on the same box (no PLE table in
RAM then). With Paul's production config (the expert RAM tier named at 8 GiB) the same rc counted the tier, chose
`direct` (7.29 GiB of room) and ran fine.

The mechanism, in the code:

* the decision (generate.cpp's `--ple-io auto` block, then at :7179) read the tier from `o.resident_budget` - the
  `--resident-budget-gib` figure. The stock config names no budget, so the tier counted 0 ("less the 0.00 GiB
  expert tier").
* but the config left the tier on auto - the resident mode on (`--resident-experts` / `--resident-cpu-experts`,
  `o.resident_cpu_experts`), no budget: FileExpertSource's what-fits path (expert_source.cpp's
  `pin_cache_complement`, `kResidentWhatFits` at :3998, sized by `detail::clamp_resident_budget` at :4034 - the
  available RAM there less the resident headroom and the clamp's 256 MiB) sizes the tier AFTER the decision, and
  it takes the RAM the PLE table already holds: the table's pages, unlocked when its mlock failed, are reclaimable
  file pages (the GGUF is mapped MAP_PRIVATE read-only - gguf_reader.hpp:442), so the MemAvailable the what-fits
  path re-reads still counts them. Table (10.73) + tier (what-fits over the same bytes) + K/V + the rest went past
  the machine's RAM; the kernel killed the engine.
* the pure rule itself (ple_auto.hpp's `decide`) was right - it subtracts `f.tier`; the bug was the figure the
  engine handed it.

## The fix (the plan's parts, one commit each)

**Step 1 (d3ad433d8) - one RAM plan: the decision counts what the tier WILL take, not 0.**
generate.cpp:7189-7204: when the resident mode is on (`o.resident_cpu_experts`) and the budget is auto
(`o.resident_budget == 0`), the tier counted is the tier's own auto sizing -
`strata::core::detail::clamp_resident_budget(FileExpertSource::kResidentWhatFits, hm.available, hm.commit,
o.resident_headroom)`, the SAME function the tier's what-fits path calls, on the same `host_available_memory`
reading and the same headroom - not 0. One plan then covers both, and the rule the plan names holds (memory:
context-wins-over-caches): K/V first, then the caches; the PLE table in RAM is a cache - it never pushes the
process over the machine's RAM. The complement's own bytes are not known at the decision (the GPU expert cache
fills below it, generate.cpp:8124+), so the counted figure is the most the auto tier can take - conservative by
design. An unreadable MemAvailable keeps the tier's want at 0, as before. The decision line carries the tier's
size as it always did (ple_auto.hpp's figures string), now the auto size instead of 0.00. On Paul's box the
counted tier is 19.96 - 4 - 0.25 = 15.71 GiB, the room is nothing under the 4 GiB margin, and the table is
`direct` - the engine starts. (The GPU expert cache the complement's bytes depend on fills at generate.cpp:8124+.)

**Step 2 (da33f6dcf) - the mlock failure also downgrades.**
generate.cpp:7243-7277: when the rule chose `ram` and the table could not be locked (`!ple_table.locked()` after
the reopen), the RAM left is read again (the same reading); under the plan's margin (`hostram::kReserveBytes`, the
4 GiB every consumer is planned beside - host_ram_plan.hpp:31) the table is pushing the process over the machine's
RAM, so it is downgraded: closed and reopened Direct with the rule's own row cache for the RAM left (`decide()` on
the new reading - no room under the margin, so the direct arm's floor-sized cache; a hand-set `--ple-row-cache`
stands), one line saying the downgrade and why, carrying the rule's own reason. An unlocked table over the margin
is left as it is (the RLIMIT_MEMLOCK shape - the lock denied, the machine not full: the pages are reclaimable and
the OS gives them back under pressure). An explicit `--ple-io` never comes here - the user's choice stands. The
reopen's options are rebuilt through one lambda (`rebuild(ram, cache_rows)`, generate.cpp:7216) shared by the
choice's reopen and the downgrade's, so the keepalive rule is stated once; the reopen's behaviour is unchanged
(same options, same close-open, same error path, same "locked in RAM / loaded (not locked)" line).

**Step 3 (7b51ce1c2) - the tier's clamp becomes the shared one definition.**
`clamp_resident_budget` moved from expert_source.cpp (the definition, then at :108) to expert_source.hpp:101-113
as an inline - same namespace (`strata::core::detail`), same signature, body verbatim, behaviour identical. The
engine's decision (step 1) and the tier's what-fits path (expert_source.cpp:4034, unchanged) and the CPU test
(step 4) all call the one function, so the plan's tier figure and the tier's own cannot drift; the .cpp definition
could not serve the CPU-only test (expert_source.cpp includes cuda_runtime.h; the test links nothing but the
headers). expert_source.cpp leaves a breadcrumb where the definition was (:108-110).

**Step 4 (ad7b655a5) - the CPU test the plan names.**
ple_auto_test.cpp:173-238, eight new checks on the module's standing shape (synthetic facts only - no model, no
GPU, no temp file), driving the rule the way generate.cpp now hands it the figures (the auto tier's size from the
tier's own clamp, `strata::core::FileExpertSource::kResidentWhatFits`):

* a fake 31 GiB host with the stock config's knobs - the evidence's shape rounded to whole GiB: 20 GiB available
  (19.96 read), 1 GiB committed K/V (0.74 read), Qwen4's 10.73 GiB IQ4_NL table (160,003,584 rows x 72 B), the
  tier on auto - chooses `direct`: the auto tier's 15.75 GiB (20 - 4 - 0.25, the clamp's figure checked exactly)
  leave no room under the margin. The decision is PRINTED with the tier's size in it ("less the 15.75 GiB expert
  tier") and checked to carry it - counted as 0 (the bug), the room was 15 and the box chose ram.
* ... or `ram` with a tier small enough that the sum stays under available - margin: the same box with a 2 GiB
  tier named (the production shape - Paul's at 8 GiB): 13.73 stays under 16, the room 13, ram.
* a 251 GiB host still chooses `ram` - the fix must not turn auto into never-ram: no tier written (the big boxes
  run none - every expert in VRAM, the setup writes none where the page cache holds them), 245 of room, ram; and
  with a 71 GiB tier named (the production shape on a big box), 174 of room, ram.
* the consequence pinned: a config that leaves the tier on auto counts the tier's what-fits size - the most it can
  take - so the table goes `direct` even on a 251 GiB host. Conservative by design; `--ple-io ram` or a named tier
  are the ways to ask for the table in RAM.

The engine's own half (the facts read at start, the close and reopen, the downgrade's re-reading) needs the model
and the card - below, the manager's.

**CHANGELOG (598f4fcb5).** One line under 1.3.5, beside the `--ple-io auto` feature line it repairs: the blocker,
the mechanism, the fix, the test, and the manager's card check.

## Files changed

* engines/qfn/src/program/generate.cpp - the decision counts the auto tier (:7189-7204); the mlock downgrade and
  the shared options builder (:7216-7277).
* engines/qfn/include/strata/core/expert_source.hpp - `clamp_resident_budget` inline, the one definition (:101-113).
* engines/qfn/src/core/expert_source.cpp - the definition's breadcrumb (:108-110); the what-fits call site
  (:4034) unchanged.
* engines/qfn/src/core/ple_auto_test.cpp - the eight new checks and the include (:5-10, :173-238).
* CHANGELOG.md - the 1.3.5 line (the section's :38).

No serve/ file, no tools/ file, no docs/ file. serve/qfn_engine.py untouched (the generated-file rule: this tree
has no generator - the file is its own source; nothing here touches it anyway). No new env read (the downgrade
reuses the `SAGUARO_SSD_KEEPALIVE` / `_WINDOW` reads the reopen already made), so test_repeatable_switches'
classification stands untouched.

## Tests run and results (CPU-only, one at a time, nice -n 19 where it matters)

The plan names one test module - ple_auto_test - and it was the only module run:

* ple_auto_test: built fresh from the committed tree (g++ 14.2.0, -std=c++20 -Wall -Wextra -Werror -O2, zero
  warnings), run: **32 checks passed** (the 24 standing + the 8 new), rc 0. The four new decisions printed
  (scratch/ple-auto-oom/test_final.out): 31 GiB host stock knobs -> direct with the 15.75 GiB tier named; 31 GiB
  host 2 GiB tier -> ram; 251 GiB host no tier -> ram; 251 GiB host tier auto -> direct (the conservative
  consequence). Run twice (before and after the final commit) - identical.
* generate.cpp: `-fsyntax-only -Wall` clean at every step (g++ 14.2.0 -std=c++20 with the CUDA 13.1 headers and
  cccl, -DSTRATA_VERSION): rc 0, the two known pre-existing warnings only (unused `w`, `p2p_ok`), none in any
  edited range - at step 1 alone (the staged tree extracted and checked), at step 2, and at HEAD.
* expert_source.cpp: `-fsyntax-only -Wall` clean at HEAD (rc 0, zero warnings).
* tests/core/file_expert_source_test.cpp: `-fsyntax-only` clean at HEAD (rc 0) - its `using
  strata::core::detail::clamp_resident_budget` reads the inline declaration (the test itself is the card-side
  module's CPU half; not run - not plan-named).

Not run: the tools/ and serve/ suites (the plan names no module; nothing they read changed - no new env read, no
marker they pin touched: the serve/ and tools/ greps for the changed log lines come back empty). The full CUDA
build (below - this box has nvcc 13.1 but no llama.cpp checkout at the pin for the build's getter, and the house
has accepted the with-headers syntax check as the verification when the full build is not the task's).

## GPU / card checks left to the manager (none run here - no GPU, no engine, no nvidia-smi)

1. The plan's card check: the release gate's served smoke on Paul (the rc1 gate's step that OOM-killed: the stock
   beta config now starts - expect the decision line to name the auto tier's size and choose `direct` on the 31 GB
   box, the engine serving, no OOM), plus the mangonel/mortar smoke.
2. The CUDA and HIP builds of saguaro-qfn at this tree (generate.cpp and expert_source.cpp were syntax-checked
   with the CUDA 13.1 headers, never compiled into the binary here); the engine binary itself, built never run.
3. The mlock-downgrade path on a card box: a config whose table does not fit beside the tier but the rule still
   resolves `ram` is hard to stage - the natural run is the lowmem-sim / a RLIMIT_MEMLOCK-capped start on a small
   box: expect "PLE table loaded (not locked)", then (under the margin) the downgrade line and the table read
   direct; over the margin, the table left unlocked and reclaimable, no line.
4. ple_auto_test and the other C++ unit modules in the card build's tests-on tree (the module runs green from the
   plain g++ build here).
5. The exactness gate the feature owes (the standing one): the same tokens auto-ram vs auto-direct on a box that
   can run both (the mode moves where the rows are read from, never what they are).

## Open questions

1. The auto-tier count is the what-fits figure - the MOST the auto tier can take. A box whose whole complement
   would have fit (the tier takes less than what-fits) now gets `direct` for the table where `ram` might have fit
   beside the smaller tier. The complement's bytes are unknown at the decision (the GPU cache fills after it), so
   the count cannot be exact without reordering the start (the tier first, PLE second - the plan's other option,
   which the decision-time facts cannot serve either). Conservative by the plan's own rule; if a box ever wants
   the table in RAM beside an auto tier, `--ple-io ram` or a named tier are the ways (the test pins this).
2. paul-server.log and paul-beta-config.json are quoted in the plan but are not in the worktree (the plan says
   "copied here"; they are not). The fix was built against the plan's quoted figures and the code's mechanism; if
   the beta config turns out to carry a different resident shape (e.g. `--resident-cpu-experts` without
   `--resident-experts`), step 1's count covers it (the condition is `o.resident_cpu_experts`, which every
   resident flag sets) - but the served smoke on Paul is the confirmation.
3. The downgrade's margin test reads MemAvailable once, after the failed lock. A box that fills further between
   that reading and the tier's pin is still exposed (the tier's own what-fits re-reads then, and the pressure
   ladder is the backstop) - the plan's rule is the one figure it asks for; a second reading at the pin would be
   a new design, not this fix.
4. The arena shape (no resident flag at all - every expert in the RAM arena): the decision counts no tier there
   (`o.resident_cpu_experts` false), as before this fix. The plan's evidence names FileExpertSource's RAM plan,
   so the beta config was the resident shape; if a future box OOM-kills in the arena shape with the table in RAM,
   the same rule wants the arena's bytes counted - out of this plan's scope, noted here.

## Hygiene

Five code/doc commits + this report, each named paths only (git add of the named files, never -A); no
Co-Authored-By / Claude-Session / Assisted-by lines anywhere; the branch was fast-forwarded to the plan's base
first (no merge, no rebase of others' work); no git stash, no pkill -f / pgrep -f; every command inside the
worktree, relative paths only (the one absolute path, /opt/llm/saguaro/.venv/bin/python, was not needed - the
tests are C++); temp files and command output under scratch/ only (gitignored); no GPU run of any kind (no CUDA/
HIP test binary, no engine, no nvidia-smi - the CUDA toolkit's headers were used for -fsyntax-only and nvcc was
never invoked); the PLAN left uncommitted; this report force-added past the shared info/exclude that names it -
the house way, disclosed above.