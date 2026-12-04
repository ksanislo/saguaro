# I1 fix round 2 - report (the re-review's findings, a3b2030b2, MERGE-WITH-NITS)

The re-review superseded the FIX-FIRST verdict of 8a5b5a1f4: its two blockers were verified fixed at HEAD and
its nits fixed or left with reasons that hold, so this round had no FIX-FIRST findings to clear - what it
listed was one medium finding (plan coverage / report completeness) and three nits. All four are addressed
below, one commit each; the previous round's report (the pointers to 44d891f6e / de27c5da1 / c6abb2305 /
62728f893) stands as committed history in REPORT-i1-issue1-pascal.md's fix-pass section. CPU-only throughout:
no GPU, no nvcc and no engine binary was run or needed in this pass (no C++ changed), and serve/qfn_engine.py
was not touched.

## Finding -> what changed

1. **(medium) Item 7 lead's `--ple-io` ask undelivered and unmentioned - fixed the report half (4388745d2);
   the measure-and-pick itself is deliberately not built, and now says so.** The review offered either a
   REPORT line stating the skip and the reason or a follow-up; the REPORT line is taken (and doubles as the
   follow-up note). REPORT-i1-issue1-pascal.md item 7 gained the two points the review asked to have on the
   record: (a) the stall guard does count PLE row reads as progress - `file_tier_activity`
   (engines/qfn/src/program/generate.cpp:1773-1800) sums major page faults plus `/proc/self/io` read_bytes
   each second and the watchdog grants up to `SAGUARO_WATCHDOG_IO_S` (default 10x the 60 s limit, #1407)
   while the file tier advances, so a cold-cache read that keeps faulting or reading is slow-not-stuck and
   cannot trip the guard, while a true hang still does - the review showed this; the REPORT had quoted the
   stall report's diagnostics but not it; (b) the lead's second half - the setup's `--calibrate` / first
   start measuring `--ple-io` direct vs mmap vs ram and picking the fastest that fits RAM - is deliberately
   not built, with the engine's own #1984/#1971/#2040 history as the rationale (the "on no platform is the
   switch made on its own" comment at generate.cpp:4737-4740: mapped reads stalled Windows prompts and
   measured 7x slower on a SATA SSD against the NVMe-calibrated 15K rows/s bar; today's probe-and-warn with
   direct kept, switching only on `SAGUARO_PLE_AUTO_MMAP=1`, is exactly the plan's "today it only warns and
   keeps direct"). A calibrate-time measure-and-pick on the actual machine is the safe design but needs its
   own implementation - a follow-up outside this issue; filing the issue itself is the manager's. Not built
   here also per the plan's own item-7 rule ("nothing to build unless you find a clear cause") and because
   nothing the reporter hit depends on it.

2. **(nit) `build.sh --arch` with a space in the list reached cmake broken - fixed (599b38a9b).**
   `--arch "61, 70"` passed the numeric gate (the `${ARCHS//;/ }` word-split in the guard loop hides the
   space) but the unquoted `$ARCHS` in the two cmake lines then split into a malformed
   `-DCMAKE_CUDA_ARCHITECTURES=61;` and a stray `70` argument, while the setup's `--cuda-arch` accepts
   spaces. Fix: one line after the parse loop strips every space from `ARCH` (tools/qfn/build.sh:32), so
   the gate and both cmake lines see one whole list. Test: `tools/test_qfn_build_sh.py`
   `SpacesInArchList.test_arch_list_with_spaces_reaches_cmake_whole` drives the script all the way through
   with a fake cmake and ninja on PATH (a fake GGML gets past the llama.cpp guard) over `--arch "61, 70"`
   with the 12.8 fake: the configure args carry one whole `-DCMAKE_CUDA_ARCHITECTURES=61;70`, neither the
   stray `70` nor the `61;` half. Verified it catches the bug: with the strip line removed the same test
   prints exactly the pre-fix split. `bash -n` clean; module 10 OK (was 9).

3. **(nit) `qfn_fit._cc` read a hypothetical dotted `"61.0"` as 610 - fixed (c09f5bcf9).** The dotted form
   is major*10+minor, so `"61.0"` became 610 where the pre-item-2 split-on-`.` read 61; no real source
   writes that form, but the function's whole remit is odd hand-written entries and a float `61.0` in a
   hand config stringifies to exactly that. Fix: a dotted major above 12 is no compute capability (12.0 is
   the highest that exists), so it is the float form of a compact number - `_cc` returns its integer part
   (`"61.0"` -> 61, float 61.0 -> 61); dotted majors <= 12 keep major*10+minor (`"6.1"` -> 61, `"12.0"` ->
   120 unchanged), compact and gfx/empty forms untouched (the review's OFF-path list). Tests:
   `test_the_arch_field_reads_pascal_in_every_written_form` grew `"61.0"` and 61.0 in the written-form
   tuple (plan() applies the Pascal env for them too) plus the explicit `_cc` pair. Verified it catches the
   bug: with the guard simulated back to the old reading the test fails (610 != 61). Module 48 OK.

4. **(nit) `--isa-floor` a silent no-op on non-QFN targets - fixed the wording, as the review scoped it
   (a622f39c9); no behaviour change.** The flag is wired only under `target == QFN_TARGET` (saguaro.py:2803-
   2807), the only engine with a SAGUARO_ISA_FLOOR knob (engines/qfn/CMakeLists.txt:43-46); on a
   maya/ds4/ling/ik2 target the switch was accepted and ignored with nothing saying so. The review's remit
   is cosmetic scope wording (the issue and every doc example are QFN's), so: the `--isa-floor` help
   (saguaro.py:11588) now says "QFN engine build" and states the QFN engine is the only one with the knob
   and that other targets accept and ignore the switch; the docs/SETUP.md switch-table row (:304) gets the
   same scope. The "by hand" section's mention (:362) is already inside engines/qfn's context and stays.
   Making the no-op loud (a warning or a refusal on non-QFN targets) would be a behaviour change beyond the
   review's remit and is left for the manager to want if they do. Verified: `saguaro.py --help` shows the
   scoped wording, ast parse clean, `tools/test_setup_qfn.py` 169 OK (1 skip).

Left as the re-review left them, reasons holding (no action this round): the `--session-dir=` single-token
form (the repo builds two-token engine args everywhere) and the extract_qfn_engine comment-join artifact
(generator behaviour; serve/qfn_engine.py is byte-identical generator output and must not be hand-edited).

## CPU tests run in this pass (one module at a time; no GPU)

- `tools/test_qfn_build_sh.py` - 10 OK (was 9; the new spaces case above).
- `tools/test_qfn_fit.py` - 48 OK (the written-form test grew, count unchanged).
- `tools/test_setup_qfn.py` - 169 OK (1 skip) after the wording change.
- Checks: `bash -n tools/qfn/build.sh`, `ast.parse` of saguaro.py, `saguaro.py --help` (both new switches
  and the scoped `--isa-floor` wording render).

The other thirteen modules of the review's re-run list touch no code this pass changed (the C++ and the
engine sources are untouched); the review re-ran all sixteen green at a3b2030b2 and nothing here moves them.

## GPU tests for the manager (none run here - the cards serve other work)

The seven items in REPORT-i1-issue1-pascal.md's "GPU tests this branch needs" stand as listed; this pass
changes no GPU-facing behaviour (build.sh argument handling, a CPU-side planner read, doc wording, report
prose), so nothing was added or withdrawn. The two that accept the fixed blockers on a card remain **item 1**
(the P40-box `--setup` end to end - the CMake line must carry `-DSAGUARO_QFN_ISA_FLOOR=avx`, never `=auto`)
and **item 3** (the kill-and-restart arena wait - with a live holder it must stop early, one "waiting up to
20 s" line, and "the memory arrived after N s" timed at the arrival). Item 2's manual-build parity run is
unaffected unless it exercises `--arch` with spaces, which the new test covers on CPU.