# FIX-REPORT nc-n0-1 - disposition of every REVIEW-RESULT.md finding (written 12-18, unattended fix run)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST, at 401b112c10) against PLAN-nc-n0-1.md and REPORT-nc-n0-1.md.
One FIX-FIRST driver (F1), two nits (N1, N2), three INFO items (I1-I3). N1 is fixed and committed (bec076246d);
F1 and N2 carry the review's own dispositions - F1 is a box action / Ken amendment the review states needs no code
change, N2 is scoped by the review to N0.2 - each argued below with what was verified first-hand. No GPU was touched:
everything here is CPU-only, ctest ran under CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi, no CUDA/HIP source added.

## F1 (FIX-FIRST driver) - real-weight slice goldens do not exist: NOT fixed here; box action / Ken amendment, the manager's call

What the review found (REVIEW-RESULT.md:39-53): the N0.1 row (ref/PLAN-nemochonk.md:312 via PLAN-nc-n0-1.md:3)
requires goldens "on real-weight slices (layers 0-6: GDP, dense, the first DSA + MoE)". The slice harness landed and
is tested end-to-end on the tiny model (tools/nemochonk/goldens.py:261-289 slice_model, :292-313 run, the slice/run
subcommands :326-336; tools/nemochonk/test_fixtures.py:202 test_slice_run_end_to_end - re-run green by the review),
but the goldens themselves do not exist: no NemoChonk GGUF is on the box, and REPORT-nc-n0-1.md:32-34 discloses the
item as "Not run" with the exact commands.

What I verified first-hand (worktree-contained, relative paths):

- No NemoChonk GGUF or safetensors exists anywhere in the worktree: the only .gguf in the tree is data/glm5-synth.gguf
  (11.7 MB, the unrelated GLM5 synthetic fixture of other jobs); `find` over the whole tree (scratch included) shows
  nothing else. A real-weight slice needs the published model (59.90 GB per REPORT:33) - absent, as the review states.
- The harness is complete and needs no change for real files: the review's I1 records that the mid-review commit
  cd37ab45c0 (tools/nemochonk/gguf.py:67-68, drop the converters' trailing-1 padding) hardened exactly the real-file
  path; slice/run were exercised end-to-end on tiny (test_fixtures.py:202) and the review re-ran that green.
- The disclosure is accurate: REPORT-nc-n0-1.md:32-34 gives the commands and the ~11 GB slice / 15-20 GB RAM figures.

Why not fixed: the review itself scopes the fix - "a box action or a plan amendment by Ken, not a code change"
(REVIEW-RESULT.md:26-30): (a) put the published GGUF on NVMe, run the disclosed commands, commit the resulting
goldens; or (b) Ken amends the N0.1 row to move the real-weight goldens to a follow-up job. Neither is reachable
from inside this worktree: the GGUF is not on the machine, this run is confined to the worktree (no outside paths,
no fetching), and no code change can synthesize real-weight goldens without the real weights - fabricating stand-ins
would be worse than the disclosed gap. The honest disposition is the review's: hand it to the manager.

Hand-back to the manager (the disclosed commands, REPORT-nc-n0-1.md:32-34; all CPU, <= 16 threads, no card time):

1. `goldens.py build` (CPU-only llama.cpp 3ea58b12 + llama_ref in scratch/).
2. Put the published NemoChonk GGUF on NVMe.
3. `goldens.py slice --blocks 7 --mtp` (~11 GB slice).
4. `goldens.py run --tokens 512 --ref` and `goldens.py run --tokens 3072 --ref` (RAM 15-20 GB, minutes / 10-20 min).
5. Commit the resulting goldens (the harness writes them; the review expects no harness change).

One flag for whoever places the file: REPORT:33 and the review call it the "ggml-org MXFP4+BF16 GGUF (59.90 GB)",
but the plan's own MANAGER NOTE (PLAN-nc-n0-1.md:19-22, from the published GGUF headers) says ggml-org's MXFP4 file
is MXFP4 experts + Q8_0 dense - NOT BF16 dense - and that the BF16-dense file is unsloth UD-Q8_K_XL (58.0 GB), with
Q8_0 dense the primary real-weight path. ref.py decodes both Q8_0 and BF16 dense (REPORT:36; the review's check 5
confirms the mx layout mirrors the published experts/dense split), so the disclosed commands work with either file -
the manager should confirm which publication to place before running step 3.

## N1 (nit) - the family's tests could silently vanish: FIXED - bec076246d

What the review found (REVIEW-RESULT.md:57-64): both nemochonk ctest tests sit inside `if(MAYA_PYTHON3)`
(models/nemochonk/CMakeLists.txt:8-9), so on a box without python3 the fixture check and the C++ test drop with no
warning - the family's only N0.1 gate would disappear silently; and `add_subdirectory(models/nemochonk)` sits outside
MAYA_BUILD_TESTS (CMakeLists.txt:2909-2910), harmless per the review but noted.

What I changed (bec076246d, models/nemochonk/CMakeLists.txt, +2 lines): an `else()` branch on `if(MAYA_PYTHON3)` with
`message(WARNING "nemochonk: python3 not found - nemochonk_fixtures and nemochonk_ref_test are NOT registered")`,
mirroring the house precedent for an unregistered test (CMakeLists.txt:2862-2868, the expert-parity
"NOT registered" STATUS - WARNING here because python3's absence on a dev box is more likely accidental than an
optional input's absence). The review offered two options (configure-time WARNING/STATUS, or unconditional tests
with a skip); the warning is the minimal change, matches house style, and leaves ctest semantics untouched.

The `add_subdirectory` placement was left as-is on the review's own judgment ("harmless - INTERFACE, nothing
compiles"; the plan's requirement is that the tests be in ctest, which they are, inside `if(MAYA_BUILD_TESTS)`);
moving it would drop the target from non-test builds for no plan gain.

Verification (CPU only):

- Warning logic: on a box without python3 `find_program` stores `MAYA_PYTHON3-NOTFOUND` - the documented convention
  (`cmake --help-command find_program`: "If nothing is found, the result will be <VAR>-NOTFOUND") - and a
  `<VAR>-NOTFOUND` value is falsy, taking the else branch. Proven with a minimal repro project under cmake 3.31.6
  (warning fires on the falsy value). Note for the record: `cmake_minimum_required` 3.16 vs 3.24 changes whether a
  pre-set `-D` cache value survives `find_program` (3.16 keeps it, 3.24 re-searches and overwrites), so a `-D`
  simulation inside the real 3.24 project re-finds python3; on a box genuinely lacking python3 there is no pre-set
  value, the search fails as documented, and the warning fires.
- Real project: reconfigure of scratch/build rc 0 with python3 present (tests registered, no warning - the happy
  path); `ninja -C scratch/build`: no work to do (CMake-only change, no TU touched).
- ctest - the plan-named test module (PLAN-nc-n0-1.md:15), run one at a time, under `CUDA_VISIBLE_DEVICES=` and
  `TMPDIR=scratch/tmp` as the review did. First run: 96/101 - the 5 aborts (host_ram_test, lock_test, ds4_slots_test,
  exit_save_test, stdout_swap_test) are a pre-existing environment quirk, not this change: `std::filesystem::
  temp_directory_path()` throws ENOENT when the relative TMPDIR cannot be resolved from the tests' working directory
  (scratch/build), and scratch/build/scratch/tmp did not yet exist in this build dir; both nemochonk tests passed in
  that same run, and host_ram_test passes on re-run once the directory exists (a later test in the first run created
  it). Re-run: 101/101 (99 base + nemochonk_fixtures + nemochonk_ref_test), matching the review's two 101/101 runs.
  Logs: scratch/ctest-fix-n1.log (first run, the 5 quirk aborts), scratch/ctest-fix-n1-2.log (re-run 101/101),
  scratch/cmake-fix-n1.log, scratch/cmake-fix-n1-nowarn.log, scratch/cmake-fix-n1-debug.log (the find_program traces).
- tools/nemochonk/test_fixtures.py was not re-run: no Python code changed, and ctest's nemochonk_fixtures exercises
  the same goldens.py check path (sha256-pinned regeneration + per-seam bars) - it passed in both runs above.

## N2 (nit) - two model constants hardcoded in the GGUF->geometry path: NOT fixed - the review scopes it to N0.2

What the review found (REVIEW-RESULT.md:66-71): tools/nemochonk/ref.py:44 hardcodes
`squared_relu_tanh_clamp_scale: 16.0` and :49 `num_householder: 3`; neither is carried in the GGUF, so from_params'
validation (tools/nemochonk/geometry.py:77-78) cannot catch a disagreement with a real model's params.json.

Why not changed here: the review itself puts the fix in N0.2 - "Safe for N0.1 (the plan's model facts fix both, and
test_nano_geometry_is_the_plans pins them for nano), but N0.2's loader must read both from params.json rather than
inheriting them from geometry_from_gguf" - and N0.1 has nothing to read: the real params.json is not in the worktree
(geometry.py:161-175 NANO_PARAMS is the plan's model facts, and from_params already rejects any value other than
16/3, so the tiny/nano paths are pinned and safe). Changing geometry_from_gguf's interface now would touch the
harness that produced the committed goldens (byte-identical regeneration verified by the review) for zero N0.1 gain.
Carried as an N0.2 requirement - it is already in the review's follow-up list (REVIEW-RESULT.md:220-221).

## INFO items - no action owed

- I1 (cd37ab45c0 sound): reviewed on its merits by the reviewer; no action.
- I2 (full tools suite, check_env_ban, from-scratch step count not re-run): not plan-named modules; not re-run here
  either. The plan-named module (ctest) was run - twice, above.
- I3 (the two rounding edges): verified against the pinned llama.cpp by the reviewer, not defects; no action.

## GPU / card work owed to the manager

None from this fix - it is CPU-only: no CUDA/HIP source added or built, ctest ran under CUDA_VISIBLE_DEVICES=, no
engine run, no nvidia-smi, and no GPU test exists to defer. The follow-ups remain exactly the review's list
(REVIEW-RESULT.md:209-221): F1's box action (place the published GGUF - confirm which publication per the flag above -
then slice/run and commit the goldens), the one community release-named GGUF header read (~25 MB range read) before
N0.2 relies on the orig name map, and N2's params.json reads in N0.2.

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (no /tmp, no /opt/llm, no other
/data/llm folder; the venv python was not needed). No cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents,
no questions asked; every step decided and carried through. Scratch: all logs and the two throwaway configure dirs
under scratch/ (the ~1.3 GB cfg-nopy/cfg-nopy2/cfgtest dirs removed after use; logs kept). The plan-named test module
(ctest) run one at a time. Commits: named-path adds only (bec076246d = models/nemochonk/CMakeLists.txt; this report),
plain messages, no Co-Authored-By / Claude-Session / Assisted-by lines, no push. tools/review_lint.py lints
REVIEW-RESULT.md (already OK at the review); it does not apply to this report.