VERDICT: MERGE

# REVIEW-RESULT - int-136-buildfix3 (git diff 39e2655..HEAD, HEAD = 2d7d3edfbd)

Reviewed 2026-12-10, read-only per REVIEW-BRIEF.md; this file is the only artifact written. No GPU, no ROCm and no
nvcc on this host, per the task's rules - the gfx1201 build and the compiler-grade HIP syntax check stay the
manager's (section "Left to the manager").

## Scope

The brief's range 39e2655..HEAD carries the whole 1.3.6 integration (405 files; already reviewed at c1e1319a40 and
the buildfix / buildfix2 reviews). The task's work is the three commits on top of the plan's base 07edddee24
("Base: saguaro/q1-int-136b (07edddee2)"), which I confirmed is a descendant of 39e2655 - the report's base
disclosure (the branch was fast-forwarded to 07edddee24 before any edit, REPORT:10-14) holds:

  9c729ebef1  step 1  src/ds4/ds4_model.cu                                   (the graphs port's four dangling members)
  aff863a89c  step 2  tools/check_hip_compat.py, tools/test_hip_compat.py    (the dangling-declaration gate)
  2d7d3edfbd  the report

I reviewed those three commits against PLAN-int-136-buildfix3.md and REPORT-int-136-buildfix3.md.

## Verdict

MERGE. The step-1 fix is correct and minimal; the step-2 gate works and is wired into the tool's exit code; the
report's claims check out against the tree. I found no correctness bug, no behaviour change with the feature off,
no lock / thread / stdout-interleaving hazard, no generated-file edit, no path outside the repo, no secret.

## Findings

None. No HIGH / MEDIUM / LOW / INFO finding rises to a change request. The two clarifications below are
confirmations, not defects.

## What I verified (file:line)

### Step 1 - src/ds4/ds4_model.cu (commit 9c729ebef1, 8 insertions / 1 deletion, three hunks)

- The four names are exactly the ones the graphs port left dangling. On the pre-fix file (scratch/prefix_ds4_model.cu,
  a copy of 9c729ebef1~1) the new gate reports precisely graphs_on / graphs_armed (declared :25305), graphs_arm
  (:25408), graphs_run (:25793) and nothing else - matching REPORT:140-143 ("exactly the four true positives
  tree-wide").
- wait_seed (src/ds4/ds4_model.cu:8643-8645): the `if (graphs_armed && graphs_on) return true;` early return is
  behind `#if !defined(MAYA_USE_HIP)`. On HIP the seeding wait (the cudaStreamWaitEvent loop at :8646-8647) always
  runs - the pre-port behaviour.
- forward()'s tail (:25183-25195): the graphs-only host sync loop is behind the same guard; on HIP every window
  still ends in the eager head-device sync at :25176.
- The `#else` (:26187-26191) gains two inert stubs beside the pre-existing graphs_want one:
  `bool graphs_run(int64_t, int, std::string&) { return false; }` (:26189) and `void graphs_arm(bool) {}`
  (:26190). Signatures match the sole call site `graphs_run(p0, T, err)` (:25160, inside `if (graphs_want(p0, T))`,
  which the graphs_want stub keeps false on HIP, so the stub is never reached) and the unguarded forwarder
  `void Model::graphs_arm(bool on) { p_->graphs_arm(on); }` (:29238, declared src/ds4/ds4_model.hpp:437, called
  from ds4_main.cpp:5678 / :5738 / :5745 / :5748).
- CUDA path unchanged: both guards evaluate true when MAYA_USE_HIP is undefined and the stubs sit in the `#else`
  CUDA never compiles. The only source edit outside the guards is a comment reflow at :8641-8642, so the compiled
  CUDA object is unaffected. (Clarification, not a defect: the report's "byte-identical" (REPORT:74-75) is about
  the compiled path; the file's comment text did change, so the source file is not byte-for-byte identical.)
- Guard balance: the file's #if stack ends at depth 0 (max depth 3), checked with the tool's own stripper.
- The graphs never ran on HIP before the port, so restoring eager windows is the pre-port behaviour, not a
  regression: SAGUARO_DS4_GRAPHS and graphs_armed both first appear in d2e72e25aa (git log -S), and the port's own
  graphs_env() returns false under MAYA_USE_HIP (:25320-25321). The shim (include/maya/hip_compat/cuda_runtime.h)
  carries none of cudaGraphInstantiateWithFlags / cudaGraphExecKernelNodeSetParams / cudaGraphKernelNodeGetParams /
  cudaGraphNodeGetType / cudaGraphDebugDotPrint, so option (a) (compile the graph path on HIP) would have meant new
  shim surface plus untested on-card behaviour - the report's reason for choosing option (b) holds (REPORT:44-53).
- graphs_step (:25272) is declared just outside the CUDA-only block (which starts :25273) and is written at
  :20904 / :21046 (HIP-compiled) but only read inside the CUDA-only graphs_want (:25397); the writes are inert on
  HIP, so it is not a fifth dangling name.

### Step 2 - tools/check_hip_compat.py + tools/test_hip_compat.py (commit aff863a89c)

- The new dangling_decls(repo) gate (tools/check_hip_compat.py: dangling_decls :508, _dangling_file :448,
  _header_decls :414, decl_names :349) walks src/, include/, tests/ (SOURCES at :22), skips the hip_compat and
  sycl_compat layers, and flags names a file's HIP build compiles that its own CUDA-only regions declare alone. It
  is wired into main() and joins the exit code (`dang = dangling_decls(repo)` :541,
  `return 1 if bad or ptx or hdr or ar or dang else 0` :548).
- `python tools/check_hip_compat.py` -> rc 0, all five scans clean tree-wide (I ran it).
- `python -m unittest tools.test_hip_compat` -> 10/10 OK in ~40 s (I ran it): the five existing plus the five new
  (repo-wide clean scan; the bug reproduced synthetically; suppression by an inert #else stub; a header's function
  declaration not suppressing - the forwarder case; a header's variable declaration suppressing - the exl3 case).
- The suppression design is sound for the case it exists for: a qualified HIP declaration (void Model::graphs_arm)
  does not suppress, so the forwarder's HIP use of a CUDA-only Impl member still flags; a header's function
  declaration does not suppress (a different entity), but a header's variable / type / macro does (the exl3 /
  mm3_exl3 SetArgs member-name case - include/maya/kernels/exl3.hpp:175-176 carries wbase / stride / bounds / row0).
- The pre-existing SyntaxWarning ('int' object is not callable) from _eval_if's eval()
  (tools/check_hip_compat.py:156) predates this task - _eval_if and its eval() are present in 9c729ebef1~1 - and is
  harmless (the expression is counted as compiled). The report flags it as out of scope (REPORT:156-161, :190-191);
  agreed.

### Hygiene

- One commit per step, each naming only its own files; none of the three messages carries an attribution trailer.
- serve/qfn_engine.py is untouched, and the generator pair the brief names (engines/qfn/serve/server.py,
  tools/saguaro/extract_qfn_engine.py) does not exist in this tree, so the generated-file check is moot here (the
  report says the same, REPORT:152-154).
- No locks, threads or stdout interleaving added: the only new output is the gate's print() lines in a CLI tool.
- No absolute paths and no secrets in any added line (scanned the three-commit diff).
- The report file is force-added because REPORT-int-136-buildfix3.md sits in the repo's local exclude (confirmed:
  the exclude entry matches at line 1001); the entry is left as it is, per the report (REPORT:5-8).

## Left to the manager (no GPU / no ROCm on this host, per the task's rules)

The report's section 4 is accurate and I add nothing to it:

1. mortar's gfx1201 build-hipt of the 1.3.6 integration - the real gate for both reported errors (:25180, :29231
   pre-fix line numbers). Nothing on this host substitutes for it.
2. `python tools/hip_syntax_check.py --rocm <install> --arch gfx1201 --ggml <llama.cpp>` on a ROCm host - the
   compiler-grade check this plan's break slipped past (it covers src/ but not engines/qfn).
3. On-card, if a runtime pass is wanted: saguaro-ds4 decode on HIP (the eager path this fix restores) and
   --graphs-check on HIP, whose "IDENTICAL" is now known to be vacuous (REPORT section 5.1).
4. Paul's CUDA 12.0.140 box only if a rebuild is desired anyway - step 1's CUDA path is unchanged.

I could not run nvcc here (not installed), so the report's "nvcc 13.1 -arch sm_75 -c src/ds4/ds4_model.cu rc 0"
(REPORT:129-134) is taken on trust; the structural checks above (balanced guards, unchanged CUDA path) are what I
could verify independently, and they support it.