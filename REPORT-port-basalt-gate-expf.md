# REPORT-port-basalt-gate-expf

Plan: ./PLAN-port-basalt-gate-expf.md - port basalt's gate-paths' expf consistency (the 12-07 intake survey's
top-10 item 3: jesdga95/basalt 2bf7cb03, PR #1580) onto our tree. The item arrived marked AUDIT FIRST
("establish which reference each parity gate actually pins ... then unify or document; NUMERICS-CHANGING for any
site that moves"), so the audit is answered first (section 1); it found the item applies, and the port follows
(sections 2-3). Base: saguaro/dev (ec20e9978, the 1.3.4 merge) + this branch's four commits. Target 1.3.6 -
VERSION/CHANGELOG untouched (the release process owns them; the sibling ports rode the same shape). No GPU run
of any kind; the manager's list is section 6. The intake report was copied in as the plan says
(scratch/REPORT-up-basalt-1207.md, recovered from this repo's history at 4335a9de9 - it stays untracked in
scratch/; this task's report is committed past the shared REPORT-*.md exclude with -f, the house way the sibling
port's report set). One network read disclosed: the upstream commit and PR were fetched with `gh api` /
`gh pr view` (the intake report's own method) - the commit is not in this repo's object store; everything else
stayed inside the worktree.

## 1. The audit (the item's condition, answered first)

**What upstream did.** 2bf7cb03 ("qwen4exp: build the decode write gates with expf", PR #1580, fukc-gihtub,
12-06): three one-line edits - `sigmoidf_`'s `__expf(-x)` -> `expf(-x)` in cvec.cu (the pending write),
fused_gr_body.inc (the body-copy fold) and hc_fused.cu (the hc_fused read) - "matching the other gate paths"
(their FP8-mix fold hc_fp8_mix.cu and gr_write already used the precise expf). The PR's why: "the same gate
should produce the same bits whichever path computes it". Its measured impact: the FP8 pack's tokens IDENTICAL
(the flipped gates were not on its live path), the non-FP8 Flash-Next pack's bits CHANGE (the conv fixture
diverges at generated token 29) - "the intended scope of the change". The PR is CLOSED (mergedAt null) but the
commit is present in the repo and the intake survey read it on main. All their builds use default CUDA flags
(not --use_fast_math), so expf is the precise one there.

**Our tree, audited.** The same family is split the same way, and the split is real at the machine level:

- Precise expf: gr.cu:66-67 (silu_f/sigmoid_f - "silu and sigmoid exactly as `ref/gr.py` writes them", the
  transcription of the model's reference, pinned by gr_parity against the host reference at a summation-order
  tolerance), gdn.cu:35-36, ple.cu:68/126 - none of these three is on the --use_fast_math adapter list (cited in
  the build paragraph below), so their expf is the precise one on the machine; these are the load-bearing precise
  counterparts.  Three more spell `expf` precisely in source but sit ON that fast-math list, so on the machine
  their expf folds to __expf like the sites below - listed for completeness, not as machine-precise counterparts:
  native_gr_postops.cu:36/46, native_gdn_preprocess.cu:51/65/95, native_qsa.cu:100.
- __expf: fused_gr.cu's sigmoidf_ (the fused hyper-connection read - the DEFAULT read under --native:
  generate.cpp:4081 sets gr_native_mmvf, layer.cpp:3608's fused flag takes it, layer.cpp:3673/3675 pick
  fused_gr_read over gr_read), cvec.cu's sigmoidf_ (the pending control-vector write, bitwise-pinned to the
  fused read's fold by cvec_parity.cpp's check 3), and the bench copy hc_q8_load_bench.cu:48.
- The SAME file's lo-SILU gate, split the same way and NOT covered by upstream's commit: fused_gr.cu folds its lo
  projection's silu gate INLINE with __expf at nine sites - 188, 372, 752, 1057, 1621, 1830, 1947, 2187 in the
  read kernels, plus the persistent-read kernel's (persist_kernel, the opt-in SAGUARO_HC_PERSIST read) at 2916 -
  each `x / (1 + __expf(-x))`, while the reference path computes the SAME gate precisely: gr.cu:66's silu_f
  (precise expf) applied at gr.cu:243 (`silu_f(t / hc)`), and the same formula at native_gr_postops.cu:46 (that
  adapter is on the --use_fast_math list, so on the machine its expf folds to __expf there too).
  This is exactly the split the audit defines - an __expf site pinned only by internal consistency, diverging from
  the reference the tree transcribes - in the very file being ported.  Upstream's 2bf7cb03 moves only the three
  sigmoidf_ lines (its patch is three one-line sigmoidf_ edits), so this port leaves the lo sites: both arms keep
  them __expf, the lo gate stays internally consistent (every bitwise gate holds - the lo sites move with nobody),
  and no parity gate pins it to the precise reference (gr_parity pins gr_read, not fused_gr_read).  Whether to move
  them behind SAGUARO_GR_EXPF_GATES - beyond upstream's commit - is the manager's call (section 6, question 7).
 - The build: strata_kernels (fused_gr.cu, cvec.cu, gr.cu) compiles WITHOUT --use_fast_math - the only fast-math
   in engines/qfn is the native_* adapter list (CMakeLists.txt:755-768, "match the pinned llama.cpp CUDA
  arithmetic contract for this adapter only", and it excludes gfx906) plus the separate mmq targets. So unlike
  a fast-math build (where expf would compile to __expf and the split would be moot), here the two spellings
  are two machine codes - exactly upstream's situation.

**Which reference each parity gate actually pins** (the item's question):

- gr_parity.cpp: gr_read against the host `reference()` - the ref/gr.py transcription, precise expf - at a
  tolerance set by summation order; the fused section compares fused multi-vs-single BITWISE, and that is
  internal to fused_gr.cu (one sigmoidf_ for all variants). NO gate compares fused_gr_read against gr_read or
  against a precise reference; the two production paths (gr_read precise / fused_gr_read __expf, selected by
  --native/--no-fused-gr) are free to differ today and nothing catches a drift.
- cvec_parity.cpp check 3: the pending write's fold is BITWISE the fused read's - internal, both __expf.
- fused_gr_check (fused_gr.cu:2683, run once per card at verify.cpp:821): the split/staged variants bitwise
  against the plain read - internal to fused_gr.cu.
- Conclusion: the __expf sites are pinned only by INTERNAL consistency - no external gate pins them to a
  reference that itself uses __expf. The family's external semantic reference (ref/gr.py, via gr.cu and
  gr_parity's host transcription) is precise. The item's "they stay and get a comment" branch therefore does
  NOT apply: the __expf form is the minority spelling, it is what the default production path folds, and it
  diverges from the reference the tree itself transcribes. The move is the port - behind a switch, because it
  is numerics-changing (upstream measured its own non-FP8 pack's tokens changing).

**Scope.** Ported EXACTLY the family upstream's commit covers, mapped onto our files: fused_gr.cu (our fused
read's body IS fused_gr.cu - we have no fused_gr_body.inc split) + cvec.cu (the pending write). Upstream's
hc_fused.cu has no counterpart (our fused read's gate lives in fused_gr.cu itself). Left alone, deliberately:
fused_gr.cu's OWN in-file lo-SILU folds - the lo projection's silu gate, inline __expf at nine sites
(188/372/752/1057/1621/1830/1947/2187 in the read kernels plus the persistent-read kernel's 2916) while gr.cu:66's
silu_f computes the SAME gate precisely; upstream's 2bf7cb03 moves only the three sigmoidf_ lines, so the lo sites
stay __expf on both arms (internally consistent - every bitwise gate holds, they move with nobody), and moving
them behind the switch would go beyond upstream's commit (the manager's call, section 6 question 7);
hc_q8_load_bench.cu's copy (a timing bench, EXCLUDE_FROM_ALL, --check compares its OWN two loaders - internally
consistent under either form); the legacy src/kernels/cuda/cvec.cu (the maya engine's DS4/MM3 steering - a
different engine with no fused-read partner in its tree, its fold-comment inherited from the common ancestor;
upstream's commit is qwen4exp-scoped, and the switch's default leaves it untouched either way); and every other
__expf family the intake report listed (fused_gdn vs gdn, the qsa_decode_attn/qsa_pattn softmaxes,
s2_expert_grouped's expert SiLU, dflash2, dmtp, iq_kernels, native_mmvq/native_moe - the last two compile with
--use_fast_math anyway per the adapter contract): not this commit's gate family; each owes its own audit before
any move (section 5).

## 2. What changed

- engines/qfn/src/kernels/cuda/fused_gr.cu:58-67 - sigmoidf_ wrapped in `#ifdef SAGUARO_GR_EXPF_GATES`:
  off (default) keeps today's `__expf` line verbatim; on takes the precise `expf`. Comment records the family,
  the two forms and the switch.
- engines/qfn/src/kernels/cuda/cvec.cu:42-48 - the same wrap, with the fold-comment extended ("true under
  either exp form, the family moves together").
- engines/qfn/CMakeLists.txt:103-119 - `option(SAGUARO_GR_EXPF_GATES ... OFF)` + `add_compile_definitions`
  when on, the SAGUARO_Q6K_EXPERTS pattern, after the Q6K block; the comment records the audit, the KL-gate
  debt and the fast-math situation.
- NOTICE.md:20-23 - the basalt source named (jesdga95/basalt 2bf7cb03, PR #1580; MIT License, Copyright (c)
  2026 Jesús Gulfo), the option and the two files named.
- scratch/port-basalt-gate-expf/run.sh - the manager's card-window script (committed with -f past the
  gitignored scratch/, mode 644, the house way): parity / ab / kl / dry modes (section 6).

Default behaviour is bit-identical by construction: with the option off (the default), both sites compile the
exact expression they compile today - the preprocessed arms differ at exactly one line per file (verified,
section 4). The family moves together, so every bitwise gate (cvec_parity's fold, fused_gr_check's variants,
gr_parity's multi-vs-single) holds on both arms; what the ON arm changes is the folded gate's last bits, i.e.
the tokens - upstream measured the same class of change (token 29 on their non-FP8 pack).

Scope of the ON arm (the audit's in-file finding, section 1): the switch moves the sigmoidf_
(inject/hyper-connection) gate in fused_gr.cu and cvec.cu.  fused_gr.cu ALSO folds its lo-SILU gate inline with
__expf at nine sites (the eight read kernels plus the persistent-read kernel's), and those stay __expf on both
arms - upstream's commit moves only the sigmoidf_ lines.  So with the switch ON, fused_gr_read still folds its
lo gate with __expf while gr_read (the --no-fused-gr path and the reference) folds it precisely: the two
production paths remain split on the lo gate exactly as today, and the ON arm unifies the sigmoidf_ half of the
fused read's gates with the reference, not the lo half.  Whether to move the lo sites behind the same switch is
beyond upstream's commit and is the manager's call (section 6, question 7).

## 3. Files

Changed (committed, named-path): engines/qfn/src/kernels/cuda/fused_gr.cu, engines/qfn/src/kernels/cuda/cvec.cu,
engines/qfn/CMakeLists.txt (3a3943b0a); NOTICE.md (84bb34822); scratch/port-basalt-gate-expf/run.sh (82144b97c,
-f). This report (committed with -f past the shared REPORT-*.md exclude, the house way). Untracked in scratch/:
REPORT-up-basalt-1207.md (the intake report, recovered from 4335a9de9), port-basalt-gate-expf-2bf7cb03.json /
.patch (the upstream commit via gh api), delaunch.py, stub/ (cuda_runtime.h, cuda_fp16.h), build/ (the syntax-
check logs, the two CPU-only cmake dirs, the test fixtures). serve/qfn_engine.py untouched (nothing built that
flows through the extractor; the change is a build option + two kernel files).

## 4. Tests run and their results (all CPU-only, this box has no toolkit: `command -v nvcc hipcc` empty)

The plan names no test module (it says "CPU/syntax tests only"), so no repo test module was run here; the
repo's gates for this change are card tests and are the manager's (section 6).

- Syntax, both arms, both TUs: g++ 14.2.0 -std=c++20 -fsyntax-only -Wall -Wextra -Wno-unknown-pragmas
  -Wno-unused-parameter, at nice -n 19, against the scratch stub cuda_runtime.h/cuda_fp16.h, with the
  <<<>>> launches rewritten by scratch/port-basalt-gate-expf/delaunch.py (92 + 1 launches; the rewrite drops
  the launch's own arguments from the check - grid/block/shmem/stream - everything else is the real text).
  cvec.cu: clean, both arms, zero diagnostics. fused_gr.cu: rc=0 both arms; the 6 warnings are the delaunch
  harness's own artifacts (variables used only in dropped launch args), byte-identical across the arms.
- Preprocessor proof: g++ -E -P on each TU in both arms - the arms' preprocessed outputs differ at exactly
  ONE line per file, the sigmoidf_ gate line (__expf off / expf on). Nothing else in either TU moves.
- CMake, CPU-only configure in two NEW dirs (nice -n 19, cmake 3.31.6): engines/qfn configured with default
  options (the cache takes SAGUARO_GR_EXPF_GATES:BOOL=OFF; no flags.make anywhere carries the define) and
  with -DSAGUARO_GR_EXPF_GATES=ON (the cache takes ON; every target's CXX_DEFINES carries
  -DSAGUARO_GR_EXPF_GATES=1 - the same directory-scoped mechanism SAGUARO_Q6K_EXPERTS uses for iq_kernels.cu,
  so the CUDA language picks it up the same way). Both configures green.
- The card script, off-card: bash -n clean. Dry run with a synthetic config: prints the 8 parity ctest
  commands (BUILD dirs via the env), the 4 engine commands (2 reps x 2 arms alternating, the config's
  --model/--native/--serve/--batch/--slots/--tokens/--tokens-file/--max-new/--session-dir/... dropped,
  --native MODEL and --tokens-file supplied by the script), the 4 kl.py commands; writes nothing (no OUT
  dir appears). The --no-fused-gr config-arg warning fires. Parity mode ran green end to end (8/8) against a
  throwaway cmake project registering the four test names, and dies on a missing build dir, on a suite that
  does not list the gates (ctest exits 0 when it finds no tests - the trap the listing pre-check covers), on
  the production port and on bad MAXNEW/REPEATS/PORT/arg-counts. The divergence block's three branches
  (difference with position+count, identical, missing output line) and the derived-config snippet exercised on
  fabricated logs. The engine-output parsers are the ple-reader-lock card script's, verbatim.
- NOT run here (no card): the real nvcc builds, cvec_parity, gr_parity, hc_persist_parity,
  hc_persist_default_off, the ab A/B, the KL gate - all in the manager's list.

## 5. The manager's GPU list

Host classes (the plan's 12-07 PER HOST CLASS rule - say which apply): the change is in engines/qfn's
strata_kernels, compiled for CUDA and HIP, so T4 sm_75, P40 sm_61 and RX 9070 XT gfx1201 APPLY (MI50 gfx906
optionally - item 5).  Mac Metal is NOT APPLICABLE: the Metal engine stubs fused_gr_read/gr_read
(engines/qfn/metal/src/engine/stubs.cpp:202-218) and runs its own MSL gr_read
(engines/qfn/metal/src/engine/window.cpp:895), which this port does not touch.  Run run.sh per applicable class
(parity = the exactness figures, ab = the speed on vs off), and the manager grades POS/NEU/NEG per class into
plans/q1/PORT-RESULTS.md.

1. The real builds, both arms (the first real compile of the two TUs - this box has no toolkit): OFF = the
   branch at default options; ON = -DSAGUARO_GR_EXPF_GATES=ON (tools/qfn/build.sh's recipe carries the option
   through -DSAGUARO_GR_EXPF_GATES=ON on the cmake line, or configure engines/qfn directly). Both must build
   clean (-Werror if the build sets it); the ON arm is the first compile of the expf spelling in these TUs.
2. The parity gates on BOTH arms (run.sh parity BUILD_OFF BUILD_ON): cvec_parity, gr_parity,
   hc_persist_parity, hc_persist_default_off - every one must pass on BOTH arms; a red on either arm is the
   port breaking its own invariant (the family moves together), not the move working.
3. The A/B (run.sh ab BIN_OFF BIN_ON MODEL CONFIG PORT, PROMPT_TOK/MAXNEW/REPEATS): determinism WITHIN each
   arm (the verdict; exit 2 on a rep-to-rep difference) + the expected cross-arm divergence measured (first
   differing position, count) + the per-arm decode tok/s (the ON arm's figure is the precise expf's cost -
   the gate sits in the latency-critical fused read; __expf is one SFU instruction, expf a software sequence).
4. The KL gate before ANY SAGUARO_GR_EXPF_GATES=ON build ships (run.sh kl BIN_OFF BIN_ON CONFIG, then
   tools/qfn/kl.py's own recipe): the report's "the manager's KL gate before shipping" for a numerics-changing
   switch - OFF the reference arm, ON compared. The intake report's bs1p1-style float64 parity is upstream's
   measurement shape; ours is the KL-against-base-arm gate the repo owns for rounding-changing switches.
5. Optional: the gfx906/HIP compile of the two TUs (the #ifdef is compiler-agnostic - both spellings exist
   under HIP - but the first HIP compile is the real check if the card window includes an MI50), and
   hc_q8_load_bench (the manager's bench; unchanged, still __expf - internally consistent either way).

## 6. Open questions

1. Ship the ON arm at all? The default stays OFF either way; whether the ON build's tokens survive the KL
   gate (and whether its decode cost is acceptable) is the manager's measurement. Upstream's own PR is CLOSED
   unmerged with its non-FP8 pack's tokens changing - the fix's standing upstream is uncertain, which makes
   OUR KL gate the deciding measurement, not upstream's verdict.
2. The gate's decode cost: the fused read is the latency-critical default; if the ON arm's tok/s figure moves
   materially, the switch may stay OFF permanently - the code still earns its place (the split is now
   documented at both sites and switchable for a future exactness decision).
 3. The other __expf families (fused_gdn vs gdn.cu's precise gates, the qsa_decode_attn/qsa_pattn softmaxes,
    s2_expert_grouped's expert SiLU, dflash2, dmtp, iq_kernels, native_mmvq/native_moe), plus fused_gr.cu's OWN
    in-file lo-SILU folds (the nine __expf sites in the file being ported - question 7): each is its own audit
    (which reference does its parity gate pin?) before any move; native_mmvq/native_moe compile with
    --use_fast_math per the adapter contract, so their source spelling is not their machine code there. Out of
    scope for this commit, which mirrors upstream's qwen4exp gate family exactly.
4. The legacy src/kernels/cuda/cvec.cu (maya/DS4/MM3 steering) keeps __expf: if that engine ever grows a
   fused-read partner whose fold must match bitwise, the pair should move together - its inherited comment
   already points at fused_gr.cu, which does not exist in its tree.
5. The ON arm's q8 path: SAGUARO_HC_REQ8's fused read with q8 weights folds the same sigmoidf_ - it moves
   with the family (no separate handling), but the KL set's prompts exercise whichever weight forms the
   production config loads; a q8-weighted config would measure the q8 fold's divergence separately.
 6. Upstream's commit vs its PR: 2bf7cb03 is in the repo but PR #1580 closed unmerged - if the commit was
    later reverted or superseded upstream, nothing here changes (our switch gates our own default), but a
    re-survey would want to know where the commit stands on basalt's main today.
 7. Whether to move fused_gr.cu's in-file lo-SILU folds behind SAGUARO_GR_EXPF_GATES.  The lo projection's silu
    gate is folded inline with __expf at nine sites (188/372/752/1057/1621/1830/1947/2187 in the read kernels,
    plus the persistent-read kernel's 2916), while the reference computes the SAME gate precisely (gr.cu:66's
    silu_f, applied at gr.cu:243) - the audit's own split, in the very file being ported.  Upstream's 2bf7cb03
    moves only the three sigmoidf_ lines, so this port leaves the lo sites __expf on both arms: internally
    consistent (every bitwise gate holds - they move with nobody), and no parity gate pins them to the precise
    reference (gr_parity pins gr_read, not fused_gr_read; cvec_parity and fused_gr_check are internal).  Moving
    them would go beyond upstream's commit and change the ON arm's lo-gate bits, so it is the manager's call:
    extend the switch to the lo sites (the ON arm would then unify BOTH gate halves with the reference) or leave
    them (the ON arm unifies the sigmoidf_ half only).  The default stays OFF either way.
 8. The ON arm's only external check is the KL gate.  The intake item's bs1p1 treatment - a parity test with a
    float64 reference separating the old gate from the new - is not implemented here: the switch is default-off,
    the internal parity gates (cvec_parity's fold, fused_gr_check's variants, gr_parity's multi-vs-single) hold on
    both arms by construction and do not separate the two exp forms, and the repo's own gate for a
    rounding-changing switch is the KL-against-base-arm gate (section 5 item 4 records the substitution).  The
    consequence: the ON arm has no kernel-level test separating __expf from expf, so whether its tokens are
    acceptable is decided solely by the manager's KL gate (run on a card).  If a kernel-level old-vs-new
    separator is wanted before the ON build ships, it would be a new test (a float64 reference over the gate's
    inputs, compared against both exp forms), not something this branch runs.