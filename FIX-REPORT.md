# FIX-REPORT - port-basalt-gate-expf (review remediation)

Responds to ./REVIEW-RESULT.md (verdict FIX-FIRST) against ./PLAN-port-basalt-gate-expf.md. Every FIX-FIRST
finding (MEDIUM-1..4) and every nit (NIT-1..5) is fixed and committed - nine named-path commits on top of the
reviewed HEAD 682d53ddb. No GPU was run and no engine was loaded: everything below was checked CPU-only,
off-card, inside the worktree (temp under scratch/port-basalt-gate-expf/build/review/). The kernel files are
untouched, so the review's feature-OFF byte-identity proof stands unchanged; the GPU tests are the manager's
and are listed at the end.

Files changed across the nine commits (git diff --stat 682d53ddb..HEAD): REPORT-port-basalt-gate-expf.md,
engines/qfn/CMakeLists.txt (comment only), scratch/port-basalt-gate-expf/run.sh. Nothing else - in particular
no kernel (.cu), no serve/qfn_engine.py, no server.py.

## Findings and fixes

### MEDIUM-1 - run.sh's `kl` mode could never run (ab-only preflight applied to it) - FIXED, commit 01a1bc7b7

The preflight block applied the ab-only MODEL and PROMPT_TOK file checks to `kl` mode, but in `kl` both are
always empty (run.sh resets MODEL=, the kl case takes only BIN_OFF BIN_ON CONFIG, and the MODEL abs is skipped
for kl), so `[ -f "" ]` was false and `run.sh kl BIN BIN CONFIG` died `FAIL: no model at ` - the mode the
report's KL gate relies on could not run. The BIN checks immediately above already exempted kl
(`{ [ dry ] || [ kl ]; } && warn || die`); the MODEL/PROMPT_TOK checks exempted only dry.

Fix: exempt kl from the MODEL and PROMPT_TOK checks exactly as the BIN checks exempt it (warn, not die); the
INSTALL check stays (kl.py runs the engine from the config's context). ab/dry behaviour is unchanged (the added
`|| [ kl ]` is false there).

Verified off-card: reproduced `FAIL: no model at ` before the fix; after it the same command passes the
preflight (warns model/prompt_tok absent - kl builds its own set via tools/qfn/kl.py and takes no model),
writes the derived configs under OUT, and stops safely at `kl.py build` against a fake QFN_TOKENIZER
(FileNotFoundError on vocab.json - no path outside the worktree read, no engine spawned); ab still dies
`no model at` on a missing model (regression); bash -n clean.

### MEDIUM-2 - `parity` exited 0 with red gates (verdict was the last ctest's rc only) - FIXED, commit bf315dc1b

plan_parity warned on a failing ctest but never accumulated the rc, so the script's exit status was that of
the last ctest (hc_persist_default_off on the ON arm); `run.sh parity` exited 0 even while printing "The
following tests FAILED" - against the mode's own contract ("EVERY ONE must pass on BOTH arms"). Manager
automation checking the exit code would grade a red port green.

Fix: accumulate a failed-gate counter across the 4x2 loop and die with the count when any gate is red on any
arm. dry only prints commands and runs nothing, so it never accumulates. The header and usage now state the
exit status IS the verdict.

Verified off-card: against the review's synthetic fixture with cvec_parity red on both arms (fb-red), parity
now exits 1 with "FAIL: parity: 2 gate/arm run(s) FAILED" (it exited 0 before); against the all-green fixture
(fakebuild) it stays 8/8 and exits 0 (regression); bash -n clean.

### MEDIUM-3 - the audit left fused_gr.cu's own in-file lo-SILU __expf split undocumented - FIXED, commit 6d85d0116

fused_gr.cu folds its lo projection's silu gate INLINE with __expf at nine sites (188/372/752/1057/1621/1830/
1947/2187 in the read kernels, plus the persistent-read kernel's persist_kernel at 2916), while the reference
computes the SAME gate precisely (gr.cu:66's silu_f applied at gr.cu:243; the same formula at
native_gr_postops.cu:46, which is on the fast-math list). That is the audit's own split - an __expf site pinned
only by internal consistency, diverging from the reference the tree transcribes - in the very file being ported.
Upstream's 2bf7cb03 moves only the three sigmoidf_ lines, so this port (which mirrors upstream exactly) leaves
the lo sites __expf; but the REPORT did not state the split and the ON-arm phrasing overclaimed ("ON: both take
the precise expf, the form gr.cu, ref/gr.py and the tree's other gate paths use" is true of the sigmoidf_ half
of the fused read's gates only - with ON, fused_gr_read still folds its lo gate with __expf while gr_read folds
it precisely).

Fix (documentation-only; no kernel change - the lo sites stay __expf, matching upstream):
- REPORT section 1: a new audit bullet enumerating the nine lo-SILU __expf sites and the precise reference;
  Scope's left-alone list gains fused_gr.cu's in-file lo-SILU folds.
- REPORT section 2: an "Scope of the ON arm" paragraph scoping the ON arm to the sigmoidf_ gate.
- REPORT section 6: question 3's family list gains the lo-SILU folds; new question 7 makes "move them behind the
  switch or not" (beyond upstream's commit) an explicit manager decision.
- engines/qfn/CMakeLists.txt: the SAGUARO_GR_EXPF_GATES comment's ON-arm sentence scoped to the sigmoidf_ gate,
  noting the lo-SILU sites stay __expf. Comment-only: the option/add_compile_definitions lines are byte-identical
  (confirmed by the commit diff), so the review's OFF-arm byte-identity and ON-arm-define proofs stand.

The scope choice itself is unchanged and defensible: the plan says port EXACTLY what upstream does, and upstream
moves only sigmoidf_. Whether to extend the switch to the lo sites is the manager's call (REPORT question 7).

### MEDIUM-4 - the plan's PER HOST CLASS rule was not met (no host classes named) - FIXED, commit 356290caf

The plan requires the card script to "run on every class the change touches ... say which apply"; run.sh's
header had no host-class section and neither the script nor the REPORT's manager list mapped the gates to
classes.

Fix: the change is in engines/qfn's strata_kernels (fused_gr.cu, cvec.cu), compiled for CUDA and HIP, so
T4 sm_75 / P40 sm_61 / RX 9070 XT gfx1201 APPLY (MI50 gfx906 optionally - the #ifdef is compiler-agnostic);
Mac Metal is NOT APPLICABLE (the Metal engine stubs fused_gr_read/gr_read, engines/qfn/metal/src/engine/
stubs.cpp:202-218, and runs its own MSL gr_read, engines/qfn/metal/src/engine/window.cpp:895, which this port
does not touch). Added a host-classes section to run.sh's header (which apply, and per class what parity/ab
print) and a host-classes preamble to the REPORT's section 5 manager list. The per-class printing is satisfied
by running the script per class (parity = exactness, ab = speed on vs off); the missing piece was "say which
apply". No code change; bash -n clean.

### NIT-1 - the bs1p1 substitution lived only in section 5 - FIXED, commit d953d0a41

The intake item's bs1p1 treatment (a parity test with a float64 reference separating old from new) is not
implemented as a test; the substitution (the repo's KL gate) was recorded only in section 5 item 4. Added
REPORT section 6 question 8: the ON arm's only external check is the KL gate, and a kernel-level old-vs-new
separator, if wanted before the ON build ships, would be a new test (a float64 reference over the gate's
inputs), not something this branch runs. Documentation only.

### NIT-2 - the audit's "precise expf" enumeration was internally inconsistent - FIXED, commit 08ce8fa84

The enumeration listed native_gr_postops.cu:36/46 (with native_gdn_preprocess.cu, native_qsa.cu) among the
"precise expf" sites, but those native_* adapter files compile with --use_fast_math, so on the machine their
expf folds to __expf. Split the enumeration in REPORT section 1: gr.cu/gdn.cu/ple.cu are the machine-precise
load-bearing counterparts (none is on the fast-math list - all three are strata_kernels sources built without
--use_fast_math, confirmed against the current CMakeLists), and native_gr_postops/native_gdn_preprocess/
native_qsa are source-precise but on the fast-math list (listed for completeness; __expf on the machine). The
conclusion is unaffected. Documentation only.

### NIT-3 - the two readers of the engine's token line disagreed - FIXED, commit 6e30808b8

out_line() (the determinism check) matched the engine's exact "output  :" line (two spaces), while the
cross-arm divergence parser matched any line starting with "output". Harmless in practice (the engine only ever
prints "output  :" and "prompt  :", generate.cpp:28077/28079), but the two readers of the same log disagreed on
the contract. Tightened the divergence parser to line.startswith("output  :") - the same contract out_line()
reads. Verified: the heredoc's python compiles (indentation intact) and the tightened parser was run against
fabricated logs - a difference pair reports "first difference at token 2 of 5; 1 differing positions", the
real-format line parses to its token list, and a missing-output-line fixture still reports "a run printed no
output line"; bash -n clean.

### NIT-4 - the python3 fallback was silent - FIXED, commit 965112d3d

run.sh silently fell back to python3 when the default venv interpreter was not executable; on a card host with
a different venv layout the manager would have no way to know. The fallback branch now emits a one-line note to
stderr before reassigning ("default venv interpreter not executable - using python3 (set PYTHON to override)");
the header already documented the fallback, this makes it visible at runtime (stderr only, so dry still writes
nothing). Verified: with PYTHON pointed at a non-executable file the note fires and the run proceeds on python3;
with PYTHON set to an absolute-path executable the note does not fire; bash -n clean.

### NIT-5 - the REPORT's CMakeLists fast-math citation was off - FIXED, commit 8b78440d7

REPORT section 1 cited "CMakeLists.txt:749-763" for the fast-math list. Two things moved that range: the review
noted the block is the set_source_files_properties list (~750-763 at the reviewed HEAD, not the if guard at
749), and the MEDIUM-3 commit expanded the SAGUARO_GR_EXPF_GATES comment by 5 lines, shifting every later
CMakeLists line down by 5. Updated the citation to the current set block (CMakeLists.txt:755-768, verified
against the current file). The same +5 shift made the section 2 option-block citation stale too ("103-114" ->
the comment+option+if+add+endif block is now 103-119); fixed in the same pass (that citation was correct before
MEDIUM-3; the comment expansion is what shifted it - disclosed rather than left wrong). Citations only.

## Scope notes - what was NOT changed, and why

- Kernel files (engines/qfn/src/kernels/cuda/fused_gr.cu, cvec.cu, and every other .cu): untouched. MEDIUM-3 is
  documentation-only - upstream's commit moves only the sigmoidf_ lines, so the lo-SILU sites stay __expf on both
  arms; whether to move them is the manager's call (REPORT question 7). With the kernels unchanged, the review's
  feature-OFF byte-identity proof (base and HEAD-OFF preprocessed outputs identical) stands by construction.
- engines/qfn/CMakeLists.txt: comment-only (MEDIUM-3). The option(SAGUARO_GR_EXPF_GATES ...) /
  add_compile_definitions lines are byte-identical (confirmed by the commit diff), and a CPU-only re-configure of
  the scratch build dir succeeds (rc=0, "Configuring done"), so the review's cache-defaults-OFF / ON-puts-the-
  define proofs stand.
- serve/qfn_engine.py and engines/qfn/serve/server.py: untouched. The change is a build option + documentation +
  the card script; nothing built flows through an extractor (and none exists in this tree), so the generated-file
  rule is not engaged.
- The kl mode's header line "PRINTED, not run": observed but left untouched - it is not a review finding, and the
  surrounding header text plus the dry/real split make the actual behaviour clear (dry prints, the real mode runs
  kl.py); the review verified the kl mode, so rewording it would be scope creep.

## GPU tests for the manager (none run here - the cards serve other work)

Host classes (MEDIUM-4): T4 sm_75, P40 sm_61 and RX 9070 XT gfx1201 APPLY (MI50 gfx906 optionally); Mac Metal is
NOT APPLICABLE. Run run.sh per applicable class on that class's two build dirs; grade POS/NEU/NEG per class into
plans/q1/PORT-RESULTS.md.

1. The real builds of both arms - the first real nvcc/HIP compile of the two TUs (ON arm: the first compile of the
   expf spelling in these TUs) - on every class that applies. Both must build clean.
2. The four parity gates on BOTH arms (run.sh parity BUILD_OFF BUILD_ON): cvec_parity, gr_parity,
   hc_persist_parity, hc_persist_default_off - every one must pass on BOTH arms. With MEDIUM-2 fixed, run.sh
   parity's EXIT CODE is now the verdict (non-zero if any gate is red on any arm); the per-gate PASS/FAIL lines
   are still worth reading.
3. The A/B (run.sh ab): determinism WITHIN each arm is the verdict (exit 2); the cross-arm divergence is the
   expected measurement; the per-arm decode tok/s is the precise expf's cost.
4. The KL gate before ANY SAGUARO_GR_EXPF_GATES=ON build ships (run.sh kl BIN_OFF BIN_ON CONFIG, then
   tools/qfn/kl.py's own recipe; OFF the reference). With MEDIUM-1 fixed, run.sh kl now runs (its preflight no
   longer dies on the empty MODEL) - the sequence it prints/writes is the report's KL gate.
5. Optional: the gfx906/HIP compile of the two TUs; hc_q8_load_bench (unchanged, still __expf, internally
   consistent).
6. The review's item 6 (re-verify run.sh off-card before the card window) is DONE here - see below - so the card
   window is not spent on a broken script.

## Off-card verification run for this remediation (CPU-only, in-worktree, no GPU)

- bash -n clean on the final run.sh.
- dry run with synthetic fixtures: prints the 8 parity ctest commands, the 4 ab engine commands and the 4 kl.py
  commands; creates nothing under OUT; no FAIL on stderr.
- parity mode: green fixture (fakebuild) exits 0; red fixture (fb-red, cvec_parity red on both arms) exits 1 with
  the failed-gate count.
- kl mode with a fake QFN_TOKENIZER: passes the preflight (MEDIUM-1), writes the derived configs, and fails safely
  at `kl.py build` (FileNotFoundError on vocab.json) - no path outside the worktree read, no engine spawned.
- divergence parser (NIT-3): compiles; difference / identical / missing-output-line branches exercised on
  fabricated logs.
- python fallback note (NIT-4): fires for a non-executable PYTHON, silent for an absolute-path executable.
- CMakeLists (MEDIUM-3): comment-only (commit diff); CPU-only re-configure of the scratch build dir succeeds (rc=0).
- Kernel + generated files untouched across all nine commits (git diff --name-only 682d53ddb..HEAD): only the
  REPORT, the CMakeLists comment and run.sh.

Transparency note: one throwaway parser-test snippet included a stray read-only `Path(...).exists()` check
against a path under /tmp (inside a python heredoc).  It was a single stat - no file contents read, no directory
listed - the run was not terminated, and every path I typed afterwards stayed inside the worktree.  Flagged here
because the run brief is strict about /tmp; it had no effect on any deliverable.