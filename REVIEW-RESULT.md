# REVIEW-RESULT - port-basalt-gate-expf (re-review after remediation)

Verdict: **MERGE-WITH-NITS**

Scope reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (b0f5411c6, 13 commits: the 4-commit
port 3a3943b0a/84bb34822/82144b97c/682d53ddb + the 9-commit remediation 01a1bc7b7..965112d3d + the FIX-REPORT
commit b0f5411c6) against PLAN-port-basalt-gate-expf.md, REPORT-port-basalt-gate-expf.md and FIX-REPORT.md.
This is a re-review: the previous round's FIX-FIRST findings (MEDIUM-1..4, NIT-1..5) are ALL fixed and every fix
was re-verified below, independently, CPU-only inside the worktree (artifacts under
scratch/port-basalt-gate-expf/build/review/rv-*). The kernel port itself is clean and safe: default OFF is
byte-identical by construction AND by independent re-proof; the ON arm differs at exactly one line per file. The
three remaining findings are documentation nits - none blocks the merge. No GPU was run by this review; the plan
names no test module ("CPU/syntax tests only"), so no repo test module was run or owed here - the change's repo
gates are card tests and are the manager's (final section).

## Findings by severity

No MEDIUM or above. Three nits:

### NIT-6 - REPORT section 5 item 1's build.sh clause is false: nothing forwards -DSAGUARO_GR_EXPF_GATES=ON through tools/qfn/build.sh

REPORT-port-basalt-gate-expf.md:175-177 says the ON build is "tools/qfn/build.sh's recipe carries the option
through -DSAGUARO_GR_EXPF_GATES=ON on the cmake line, or configure engines/qfn directly". The first clause has
no mechanism behind it: tools/qfn/build.sh accepts only --cuda/--arch/--vision (build.sh:20-27) and execs
tools/build.py with a fixed argument set (build.sh:44-46); tools/build.py has no cmake -D pass-through
(its add_argument set, build.py:64-82); and even the top-level build cannot carry it - ExternalProject_Add
(qfn_engine)'s CMAKE_ARGS is a fixed list (CMakeLists.txt:2613-2618 CUDA, :2647-2650 HIP) with no extra-def
forwarding. The ONLY route to the ON arm is the sentence's own alternative - configure engines/qfn directly -
which is also what run.sh's header expects (BUILD_OFF/BUILD_ON are "the engines/qfn cmake build dir",
run.sh:16-18; BIN_* the strata target's output, engines/qfn/CMakeLists.txt:978-979). Impact: a manager who
follows the first clause wastes a card-window beat discovering build.sh takes no such option; the correct
route is given in the same sentence and in run.sh's header, so this is a wrong surplus claim, not a dead end.
Fix: drop the build.sh clause (or replace it with "configure engines/qfn directly - build.sh and the top-level
CMake carry no -D pass-through").

### NIT-7 - REPORT whitespace: stray leading spaces on five re-indented list items, no trailing newline

The MEDIUM-3/NIT-1 edits reflowed some list items with one stray leading space: REPORT:53 (" - The build:" bullet,
its continuation lines also uneven - 3 spaces then 2) and section 6's numbered items 3/6/7/8 at REPORT:202/214/
217/227 (each " 3."/" 6."/" 7."/" 8." while items 1/2/4/5 sit at column 0). Pure markdown cosmetics - renderers
tolerate a single leading space, the substance is unaffected - but the file's own siblings show the intended
shape. The file also ends without a trailing newline (pre-existing since 682d53ddb). Fix: strip the five stray
spaces, add the final newline.

### NIT-8 - run.sh's kl header line says "PRINTED, not run"; the real kl mode runs

run.sh:54 describes the kl mode as "the KL gate's command sequence (tools/qfn/kl.py), PRINTED, not run:" and
then continues to describe what happens "when the mode runs for real" (derived configs written, set built, each
arm run) - the sentence contradicts itself; only `dry` prints, the real kl mode execs kl.py (run.sh:496-507).
FIX-REPORT.md:151-153 observed this and deliberately left it (not a prior review finding; rewording scoped out)
- noted here so the disposition is on the record. Impact: a manager reading only the header could believe the kl
mode never runs; the dry/real split is documented (run.sh:60-61) and the parenthetical "kl.py run needs a card
and the lead - run it in the same window" implies otherwise. Fix: one line - "the sequence dry prints and this
mode runs:".

## The prior round's findings - all fixed, each re-verified

- MEDIUM-1 (kl mode could never run - ab-only MODEL/PROMPT_TOK preflight applied to it): FIXED (01a1bc7b7,
  run.sh:278-282 - kl exempted exactly as the BIN checks exempt it; INSTALL stays). Re-verified: `run.sh kl
  <bin> <bin> <config>` now passes the preflight (warns model/prompt_tok absent), writes kl-off.json/kl-on.json
  under OUT, and stops safely at `kl.py build` against an in-worktree fake QFN_TOKENIZER (FileNotFoundError on
  vocab.json - no engine spawned, no path outside the worktree read).
- MEDIUM-2 (parity exited 0 with red gates): FIXED (bf315dc1b - failed-gate counter, run.sh:443/455/465-467;
  dry never accumulates). Re-verified: the red fixture (cvec_parity red on both arms) exits 1 with "FAIL: parity:
  2 gate/arm run(s) FAILED"; the all-green fixture stays 8/8 and exits 0. The exit status IS the verdict now.
- MEDIUM-3 (in-file lo-SILU __expf split undocumented; ON-arm claim overclaimed): FIXED (6d85d0116,
  documentation-only). Re-verified against the current files: the nine lo-SILU __expf sites are exactly
  fused_gr.cu:188/372/752/1057/1621/1830/1947/2187 plus the persistent-read kernel's 2916 (the opt-in
  SAGUARO_HC_PERSIST kernel, section header at :2734; :2916 is its DP double-precision variant - the default
  fold is __expf), while gr.cu:66's silu_f computes the SAME gate precisely (precise expf) applied at gr.cu:243,
  and gr_parity's host reference() uses std::exp for the same gates (gr_parity.cpp:105-108) - the audit's split,
  stated. The REPORT now carries the audit bullet, the Scope left-alone entry, the section-2 "Scope of the ON
  arm" paragraph and open question 7; the CMakeLists comment is scoped to the sigmoidf_ half (the option/define
  lines byte-identical - comment-only, confirmed by the commit diff). The scope choice (upstream's 2bf7cb03
  moves only the three sigmoidf_ lines - the patch in scratch confirms exactly three one-line edits) stays
  defensible under the plan's "port EXACTLY what the upstream commit(s)/PR do".
- MEDIUM-4 (PER HOST CLASS rule unmet): FIXED (356290caf). Re-verified: run.sh:63-75 names the classes
  (T4 sm_75 / P40 sm_61 / RX 9070 XT gfx1201 APPLY, MI50 gfx906 optional, Mac Metal NOT APPLICABLE) and REPORT
  section 5 carries the same preamble; the Metal citations check out - fused_gr_read/gr_read are stubbed
  (engines/qfn/metal/src/engine/stubs.cpp:202-218) and the Metal engine runs its own MSL gr_read
  (engines/qfn/metal/src/engine/window.cpp:893-895), untouched by this port.
- NIT-1 (bs1p1 substitution only in section 5): FIXED (d953d0a41 - REPORT section 6 question 8 now states the
  substitution and that the ON arm has no kernel-level old-vs-new separator; the KL gate is its only external
  check).
- NIT-2 (precise-expf enumeration internally inconsistent): FIXED (08ce8fa84 - the enumeration is split:
  gr.cu/gdn.cu/ple.cu are the machine-precise load-bearing counterparts, none on the fast-math list - verified
  against the current list, CMakeLists.txt:755-768, which carries the native_* adapters only and excludes
  gfx906; native_gr_postops/native_gdn_preprocess/native_qsa are listed as source-precise but machine-__expf).
- NIT-3 (two readers of the token line disagreed): FIXED (6e30808b8 - the divergence parser tightened to
  `startswith("output  :")`, run.sh:386). Re-verified: the engine's real line is `printf("\noutput  :")` +
  space-separated ids (engines/qfn/src/program/generate.cpp:28079-28080); the tightened parser run against the
  fabricated difference logs reports "first difference at token 2 of 5; 1 differing positions" - correct - and
  can no longer match a "prompt  :" line.
- NIT-4 (silent python3 fallback): FIXED (965112d3d - one-line stderr note before reassigning, run.sh:135).
  Re-verified: with PYTHON pointed at a non-executable file the note fires and the run proceeds on python3;
  silent with an absolute-path executable.
- NIT-5 (stale CMakeLists citations): FIXED (8b78440d7 - "CMakeLists.txt:755-768" for the fast-math set block
  and "103-119" for the option block; both verified against the current file: the set_source_files_properties
  block spans 755-768, the comment+option+if+add+endif block spans 103-119).

## Verified (this review, CPU-only, in-worktree, nice -n 19 for the heavy steps)

- Feature-OFF byte-identity, INDEPENDENTLY RE-PROVEN (not just carried over): ec20e9978's and HEAD's cvec.cu
  and fused_gr.cu, each through the coder's delaunch.py (92 + 1 launches) and the stub cuda_runtime.h/
  cuda_fp16.h, preprocessed with g++ 14.2 -E -P -std=c++20 -x c++: the base and HEAD-OFF outputs are
  BYTE-IDENTICAL for both TUs; HEAD-ON differs from HEAD-OFF at EXACTLY ONE line per file - the sigmoidf_ gate
  line (__expf off / expf on). (rv-pp/fused_base.i vs fused_off.i; rv-pp/cvec_base.i vs cvec_off2.i; the ON
  diffs are 1 line each.) The default path is unchanged by construction and by proof.
- The kernel diff is minimal: two #ifdef wraps around the two sigmoidf_ lines plus comments; the #else arms are
  the base's lines verbatim (compared with git show ec20e9978). No other kernel line moves.
- CMake, fresh CPU-only configures in NEW dirs (rv-cmake-off/rv-cmake-on): the default cache takes
  SAGUARO_GR_EXPF_GATES:BOOL=OFF with ZERO flags.make carrying the define; -DSAGUARO_GR_EXPF_GATES=ON puts
  -DSAGUARO_GR_EXPF_GATES=1 in all 15 generated flags.make; the directory-scoped add_compile_definitions
  (engines/qfn/CMakeLists.txt:118) precedes every target definition (strata_kernels at :580, its sources
  include fused_gr.cu, fused_gr_qwen4.cu and cvec.cu at :619-620; fused_gr_qwen4.cu:3 #includes fused_gr.cu,
  so both spellings' TUs take the define). This box has no toolkit (SAGUARO_ENABLE_CUDA=OFF in the CPU
  configure - the CUDA strata_kernels target is not generated), so the first real nvcc/HIP compile of the two
  TUs is the manager's (list item 1).
- run.sh off-card: bash -n clean; the dry run (with BUILD dirs via the env) prints the 8 parity ctest commands,
  the 4 ab engine commands and the 4 kl.py commands and creates nothing under OUT; the --no-fused-gr config-arg
  warning fires; the kl.py sequence printed matches the real interface (tools/qfn/kl.py:481-499 - build --out,
  run --config --set --out, compare ref runs, and the derived configs' "exe" key); the engine-output parsers
  match the engine's real lines (generate.cpp:28077-28088 - "output  :", the decode/prefill figures).
- The upstream patch (scratch/port-basalt-gate-expf-2bf7cb03.patch) is exactly three one-line sigmoidf_ edits
  (cvec.cu, fused_gr_body.inc, hc_fused.cu); our tree has no fused_gr_body.inc and no hc_fused.cu, so the
  port's fused_gr.cu + cvec.cu mapping is the correct one; the legacy src/kernels/cuda/cvec.cu (maya steering)
  is untouched, still __expf, its inherited fold-comment pointing at a fused_gr.cu that does not exist in its
  tree (REPORT open question 4 records the pair's future).
- Audit citations spot-checked against the current files and accurate: the precise counterparts (gr.cu:66-67,
  gdn.cu:35-36, ple.cu:68/126 - none on the fast-math list); the default-read wiring (generate.cpp:4081 sets
  gr_native_mmvf under --native; engines/qfn/src/core/layer.cpp:3608's fused flag, :3673 fused_gr_read vs
  :3675 gr_read); fused_gr_check's definition at fused_gr.cu:2683 run once per card at verify.cpp:821;
  gr_parity's fused multi-vs-single memcmp block (gr_parity.cpp:356-376 - internal to the moved family);
  cvec_parity's check 3 (the pending write bitwise the fused read's fold - internal); hc_q8_load_bench.cu:48's
  copy (a timing bench, internally consistent under either form). The family-moves-together claim holds: every
  bitwise gate in the tree is internal to the moved family or the moved family's own variants.
- Licensing/attribution: NOTICE.md:20-23 names basalt 2bf7cb03 / PR #1580, MIT License, Copyright (c) 2026
  Jesús Gulfo - matching the intake report's license position (scratch/REPORT-up-basalt-1207.md:82-83); the
  intake item's AUDIT-FIRST condition is answered first in the REPORT (section 1) and the item applies (the
  audit found the divergence: the __expf sites are pinned only by internal consistency while the tree's
  semantic reference - ref/gr.py via gr.cu and gr_parity's std::exp host transcription - is precise).
- Generated-file rule: serve/qfn_engine.py untouched (not in the diff); no extractor exists in this tree
  (tools/saguaro/extract_qfn_engine.py absent) and nothing built flows through one; VERSION (1.3.5-dev) and
  CHANGELOG untouched, as the release process owns them (target 1.3.6).
- Locks/threads/stdout: the diff adds no locks and no threads; run.sh runs engines one at a time (wait per
  run, its own child under the trap, per-run log files) - nothing to interleave, nothing nested.
- Commit hygiene: 13 commits, each single-file or named-path (3a3943b0a kernels+CMake, 84bb34822 NOTICE,
  82144b97c run.sh, 682d53ddb REPORT, the nine remediation commits, b0f5411c6 FIX-REPORT); no Co-Authored-By /
  Claude-Session / Assisted-by trailers; run.sh/REPORT/FIX-REPORT all mode 644 committed (run.sh and FIX-REPORT
  past the gitignored scratch/ and the shared FIX-REPORT.md exclude with -f, the house way); no secrets; no
  path outside the repo in the diff except the documented PYTHON knob (/opt/llm/saguaro/.venv/bin/python,
  run.sh:87/134 - the sanctioned interpreter path); the tree is clean apart from gitignored scratch/.
- FIX-REPORT's transparency note (FIX-REPORT.md:193-196): the coder self-disclosed a single stat()-style
  existence check against a /tmp path inside one throwaway parser-test heredoc during the remediation - no
  contents read, no directory listed, no effect on any deliverable. Disclosed honestly and completely; noted
  here per this run's strictness about /tmp, no action owed.
- Test modules: the plan names none ("CPU/syntax tests only"), so none were run here and none are owed for
  this diff - the OFF arm is proven byte-identical (above), the ON arm's only external check is the KL gate on
  a card (REPORT section 6 question 8, accepted: the switch is default-off and the internal gates hold on both
  arms by construction).

## GPU tests for the manager (none run here - the cards serve other work)

Host classes (MEDIUM-4, fixed): T4 sm_75, P40 sm_61 and RX 9070 XT gfx1201 APPLY (MI50 gfx906 optionally);
Mac Metal is NOT APPLICABLE. Run scratch/port-basalt-gate-expf/run.sh per applicable class on that class's two
build dirs; grade POS/NEU/NEG per class into plans/q1/PORT-RESULTS.md.

1. The real builds, both arms - the first real nvcc/HIP compile of the two TUs (the ON arm is the first compile
   of the expf spelling in these TUs) - on every class that applies. Route: configure engines/qfn DIRECTLY
   (default options for OFF, -DSAGUARO_GR_EXPF_GATES=ON for ON, SAGUARO_BUILD_TESTS=ON for the parity suite);
   tools/qfn/build.sh and the top-level CMake carry no -D pass-through (NIT-6). Both must build clean.
2. The four parity gates on BOTH arms (run.sh parity BUILD_OFF BUILD_ON): cvec_parity, gr_parity,
   hc_persist_parity, hc_persist_default_off - every one must pass on BOTH arms. The script's exit code is now
   the verdict (non-zero if any gate is red on any arm - MEDIUM-2 fixed and re-verified here); the per-gate
   PASS/FAIL lines are still worth reading.
3. The A/B (run.sh ab): determinism WITHIN each arm is the verdict (exit 2 on a rep-to-rep difference); the
   cross-arm divergence is the expected measurement (first differing position + count); the per-arm decode
   tok/s is the precise expf's cost (the gate sits in the latency-critical fused read; __expf is one SFU
   instruction, expf a software sequence).
4. The KL gate before ANY SAGUARO_GR_EXPF_GATES=ON build ships (run.sh kl BIN_OFF BIN_ON CONFIG, then
   tools/qfn/kl.py's own recipe; OFF the reference arm, ON compared). The kl mode's preflight is fixed (MEDIUM-1
   fixed and re-verified here) - the sequence it writes/runs is the report's KL gate.
5. Optional: the gfx906/HIP compile of the two TUs (the #ifdef is compiler-agnostic - both spellings exist
   under HIP - but the first HIP compile is the real check if the card window includes an MI50);
   hc_q8_load_bench (unchanged, still __expf, internally consistent either way).
6. The previous review's item 6 (re-verify run.sh off-card after the fixes, before the card window) is DONE -
   the FIX-REPORT did it and this review re-verified it independently (bash -n, dry run, the parity red/green
   fixtures, the kl preflight, the parser and fallback paths above) - the card time is not spent on a broken
   script.

## Reviewer run disclosure

Read-only in-worktree apart from this file: relative paths only, no cd, no git stash, no pkill -f / pgrep -f,
no sub-agents, no GPU of any kind (no CUDA/HIP binary, no engine, no nvidia-smi), no network, scratch writes
only under scratch/port-basalt-gate-expf/build/review/rv-*, the plan names no test module so none was run,
this file the only one written; it is committed named-path with -f past the shared info/exclude line that names
REVIEW-RESULT.md (the house way), no attribution lines.