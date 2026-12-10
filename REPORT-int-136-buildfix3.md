# REPORT-int-136-buildfix3 - the 1.3.6 integration's HIP build is consistent again: the graphs port's four dangling members (step 1), and the audit's method fixed so this class of break cannot hide again (step 2)

The report for plan ./PLAN-int-136-buildfix3.md, on the plan's base. Two commits,
named paths, no attribution trailers: step 1 is 9c729ebef1 (src/ds4/ds4_model.cu),
step 2 is aff863a89c (tools/check_hip_compat.py, tools/test_hip_compat.py). This
report file is force-added: its filename sits in the repo's local .git/info/exclude
(a setup artifact outside the worktree, line 1001), per the house rule the previous
two buildfix reports set; the entry is left as it is.

Base disclosure, as the previous buildfix report did: this worktree's branch had been
placed at 39e2655b4f, an ancestor of the plan's base. Before any edit the branch was
fast-forwarded (`git merge --ff-only saguaro/q1-int-136b`) to 07edddee24, the tip of
saguaro/q1-int-136b that the plan names ("Base: saguaro/q1-int-136b (07edddee2)"), so
the merge back carries no surprise.

No GPU, no ROCm and no llama.cpp checkout on this host, per the task's rules: the
gfx1201 build itself stays the manager's gate (section 4). What this host could check
was checked, and every check's result is in section 3.

## 1. Step 1 - the graphs port's four dangling members (commit 9c729ebef1)

mortar's gfx1201 rebuild of the 1.3.6 integration died twice in src/ds4/ds4_model.cu:
":25180 use of undeclared identifier 'graphs_armed', 'graphs_on'; did you mean
'graphs_want'" and ":29231 no member named 'graphs_arm' in 'maya::ds4::Model::Impl'".

Root cause. The graphs port (d2e72e25aa, "Port project-maya#1590: DS4 decode windows
as CUDA graphs") put the whole graph machinery of Model::Impl - the capture/replay
state, the per-window plan, the journal - under one `#if !defined(MAYA_USE_HIP)` ...
`#endif` (pre-fix :25268-:26184), with a single stub in its `#else`
(`bool graphs_want(int64_t, int) { return false; }`). Four names the port declared
there stayed CUDA-only while their uses were left unguarded:

  - `graphs_on` / `graphs_armed` (Impl members, pre-fix :25305), used by
    `wait_seed`'s early return (pre-fix :8642) and by forward()'s tail sync loop
    (pre-fix :25180 - mortar's first error);
  - `graphs_run` (Impl member, pre-fix :25793), called at forward()'s window branch
    (pre-fix :25157, inside `if (graphs_want(p0, T))` - unreachable on HIP because
    the stub keeps graphs_want false, but still compiled);
  - `graphs_arm` (Impl member, pre-fix :25408), reached through the unguarded
    forwarder `void Model::graphs_arm(bool on) { p_->graphs_arm(on); }` (pre-fix
    :29231 - mortar's second error), which ds4_main.cpp's four `--graphs-check`
    blocks call (ds4_main.cpp:5678, :5738, :5745, :5748 - also unguarded).

The plan's two options, and why the second. (a) make the graph path compile on HIP
through the shim - but the graphs never ran on HIP before the port: SAGUARO_DS4_GRAPHS
first appears in d2e72e25aa itself, and the port's own `graphs_env()` returns false
under MAYA_USE_HIP ("hipGraph untested here ... the model half stays off"); and the
shim (include/maya/hip_compat/cuda_runtime.h) maps only part of the graph API -
cudaGraphInstantiateWithFlags, cudaGraphExecKernelNodeSetParams,
cudaGraphKernelNodeGetParams, cudaGraphNodeGetType and cudaGraphDebugDotPrint have no
mapping - so (a) would mean new shim surface plus untested on-card behaviour for a
feature that has never run on AMD. (b) the uses sit under the same guard with the
pre-port behaviour - chosen.

The fix, three hunks in src/ds4/ds4_model.cu (8 insertions, 1 deletion):

  - wait_seed (:8643-:8645): the `if (graphs_armed && graphs_on) return true;` early
    return behind `#if !defined(MAYA_USE_HIP)`. On HIP the seeding wait always runs -
    exactly what every window did before the port.
  - forward()'s tail (:25183-:25196): the `if (graphs_armed && graphs_on) { ...sync
    loop... }` block behind the same guard. On HIP there is no captured window, so
    there is nothing for the host-side sync to order; every window already ends in an
    eager sync path.
  - the `#else` (:26189-:26190): two inert stubs beside the existing graphs_want one -
    `bool graphs_run(int64_t, int, std::string&) { return false; }` (never reached:
    graphs_want stays false) and `void graphs_arm(bool) {}` (the arm stays inert:
    --graphs-check's two stretches both run eager). The stubs keep the unguarded call
    site and the Model::graphs_arm forwarder linkable on HIP without touching
    ds4_main.cpp or ds4_model.hpp.

Behaviour on HIP after the fix is the pre-port behaviour: eager windows, seeding wait
per stream, --graphs-check present but vacuous (both stretches eager, so its
"IDENTICAL" is true but proves nothing about graphs - see section 5). The CUDA path
is byte-identical: both guards evaluate true when MAYA_USE_HIP is undefined, and the
stubs live in the `#else` CUDA never compiles.

## 2. Step 2 - the audit's method fixed (commit aff863a89c)

Why the previous fix's audit missed this. tools/check_hip_compat.py's four scans -
unmapped CUDA/cuBLAS names, inline PTX, missing compat headers, void* arithmetic -
all match API *names* against a fixed vocabulary (its NAME regex is
`cuda[A-Z]...|cublas[A-Z]...|CUBLAS_...|CUDA_R_...`). tools/check_pre75.py matches
pre-Pascal intrinsics only. Neither looks at C++ name visibility across preprocessor
guards: `graphs_armed` is not a CUDA API name, it is a member the same file declares
only in CUDA-only code. The port's own CPU gates (test_engine_env_names,
test_settings_doc, test_rename_upstream, check_pre75, check_hip_compat) share the
blind spot, which is why d2e72e25aa passed every one of them. The one tool that could
have caught it is tools/hip_syntax_check.py (ROCm clang, -fsyntax-only, the build's
own macros and the shim force-included) - and it needs ROCm, which neither the
integration box nor this one has.

The fix: tools/check_hip_compat.py gains a fifth scan, `dangling_decls(repo)`, over
the same scope as `unmapped` (src/, include/, tests/; the compat and sycl_compat
layers skipped). Method: walk each file with a brace-frame stack (record / function
body / control block); candidates are unqualified names the CUDA-only lines declare
at record or file scope (no function body open); a candidate is a break when the
HIP-compiled lines of the same file mention it. Suppression, in order of subtlety:

  - any unqualified declaration on a HIP-compiled line of the file - members, locals,
    parameters, macros (this is what the new #else stubs do for graphs_run /
    graphs_arm);
  - a qualified HIP declaration (`void Model::graphs_arm`) does NOT suppress - the
    forwarder's existence must not hide the Impl member it calls;
  - transitively included repo headers' HIP-compiled declarations suppress too, but
    only variables, types, using/typedef and macros - NOT function declarations: a
    header's `void foo();` is a different entity from a same-named CUDA-only member
    function (Model::graphs_arm vs Impl::graphs_arm), and letting it suppress is
    exactly how the forwarder case would slip through. (Header *variable* suppression
    is what keeps src/kernels/cuda/exl3.cu and src/mm3/mm3_exl3.cu clean: their
    CUDA-only GArgs/SetArgs share member names - wbase, stride, bounds, row0 - with
    structs declared in include/maya/kernels/exl3.hpp and src/mm3/mm3_exl3.hpp.)

The gate is wired into main() (its findings print with the fix instruction, and its
result joins the exit code). The prototype this grew from (scratch/dangle_probe.py,
untracked) was validated against the real break before being ported: on the
pre-fix tree it reports exactly the four graphs names and nothing else tree-wide.

tools/test_hip_compat.py gains five tests: the repo-wide clean scan; the bug
reproduced synthetically (two CUDA-only members, unguarded use - both flagged);
suppression by an inert #else stub; a header's function declaration not suppressing
(the forwarder case); a header's variable declaration suppressing (the exl3 case).

## 3. Checks run and their results (no GPU, no ROCm on this host)

  - `python tools/check_hip_compat.py` - rc 0, all five scans clean tree-wide
    (the new dangling scan included; it found the four names pre-fix and zero after).
  - `python -m unittest tools.test_hip_compat` - 10 of 10 OK (the 5 existing plus the
    5 new; ~41 s, the repo-wide scans dominate).
  - `nvcc 13.1 -arch sm_75 -std=c++20 -c src/ds4/ds4_model.cu` with
    `-Iinclude -Isrc -Isrc/ds4 -Ithird_party/ggml -DMAYA_VERSION="1.3.6"` - rc 0,
    a 15.7 MB object (scratch/ds4_model.o). The only file step 1 touched, compiled
    for the integration's default arch: the CUDA side is confirmed unaffected. (The
    first attempt died only on the undefined MAYA_VERSION macro CMake injects; with
    it defined the whole 29k-line TU compiles.)
  - Guard balance and the HIP/CUDA split, read with the tool's own hip_lines /
    device_lines: the file's #if stack ends at depth 0; `graphs_armed` / `graphs_on`
    have zero HIP-compiled lines (pre-fix: the two uses) and keep all 7 / 6
    CUDA-compiled lines; `graphs_run` / `graphs_arm` occur on HIP lines only at the
    call site and the inert stubs.
  - The dangling gate on the pre-fix tree (the prototype, before the fix): exactly
    the four true positives tree-wide - graphs_on, graphs_armed, graphs_run,
    graphs_arm in src/ds4/ds4_model.cu, nothing in any other file. That is the
    audit-method claim, verified both ways.
  - NOT run here, and why: `tools/hip_syntax_check.py` needs a ROCm install
    (--rocm) and third_party/llama.cpp (the GGML_FILES variants); neither exists on
    this host, and reading outside the worktree is forbidden. The house precedent
    (REPORT-int-136-buildfix.md, and the buildfix2 review) leaves that run - and the
    gfx1201 build it mirrors - to the manager. A full g++ -E HIP-world preprocess of
    ds4_model.cu was considered and not attempted: it would mean reconstructing a
    stub set for hip_runtime / hip_runtime_api / hip_fp16 / hipblas / rocblas (the
    shim's include surface) from scratch - the previous fix's stub harness was
    scratch-only and the repo_tidy gate dropped it from the index - for a signal
    (includes resolve, guards balance) that the dangling scan and the nvcc compile
    above already carry for the changed file.

One pre-existing observation, not touched (out of this plan's scope): running
check_hip_compat.py's ptx_in_hip / missing_headers scans emits
`SyntaxWarning: 'int' object is not callable` from _eval_if's eval() of some #if
expression in the tree. It predates this task, is harmless (the expression is counted
as compiled, the scans' results are correct), and fixing it would mix an unrelated
change into this report's commits.

## 4. What the no-GPU / no-ROCm rule leaves the manager

  1. mortar's gfx1201 build-hipt of the 1.3.6 integration - the real gate for both
     reported errors (:25180, :29231 pre-fix line numbers). Nothing on this host
     substitutes for it.
  2. `python tools/hip_syntax_check.py --rocm <install> --arch gfx1201 --ggml
     <llama.cpp>` on a ROCm host - every HIP source of every engine through clang's
     -fsyntax-only, the check this plan's break slipped past. (It covers src/ but not
     engines/qfn - the buildfix2 review noted that too.)
  3. On-card, if a runtime pass is wanted: saguaro-ds4 decode on HIP (the eager path
     this fix restores) and `--graphs-check` on HIP, whose "IDENTICAL" is now known
     to be vacuous (section 5).
  4. Paul's CUDA 12.0.140 box only if a rebuild is desired anyway: step 1's CUDA
     path is byte-identical, so nothing there should change.

## 5. Open questions

  1. --graphs-check on HIP is now vacuous-but-present: both stretches run eager, so
     it prints "eager and replayed identical" and "GC IDENTICAL" without any graph
     having run. The inert-stub choice keeps ds4_main.cpp and ds4_model.hpp untouched
     (minimal diff, all HIP stubs in one place); the alternative is guarding the
     four --graphs-check blocks in ds4_main.cpp out on HIP so the flag is absent
     rather than vacuous. Left as is - the stub's comment says what it is - but the
     manager may prefer the flag not to exist on HIP.
  2. SAGUARO_DS4_GRAPHS on HIP is silently ignored (the port's graphs_env() already
     returns false there). Whether a user asking for graphs on AMD should get a
     warning is a product question outside this plan.
  3. The _eval_if SyntaxWarning above: worth a small fix in its own task, so the
     audit tool runs warning-clean.