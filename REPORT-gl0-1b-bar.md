# REPORT-gl0-1b-bar.md — job gl0-1b-bar (Muse Glimmer 1.5 30B: set the real-slice check bar per the manager's 12-20 ruling)

Base 0662fe03b (saguaro/q1-gl0-1b-real-goldens review tip), branch saguaro/q1-gl0-1b-bar. Commits: c278dd06f
(step 1 - check-real at the 12-20 bar), a1f7cf609 (step 2 - grade() + its tests), this REPORT + BLOCKED.md.
CPU only, no cards: no GPU/engine runs, no nvidia-smi, no CUDA/HIP compiled or invoked. The only interpreter
used was /opt/llm/saguaro/.venv/bin/python (3.13.5, numpy 2.5.3; no pytest, so the tests are unittest). Nothing
was read, listed or written outside the worktree except that interpreter; every temp file went under scratch/.

## What the plan asked for, and what was built

PLAN-gl0-1b-bar.md implements the manager's 12-20 ruling on the real-slice check bar that BLOCKED.md (previous
job) had flagged as a manager-only decision. Two steps.

**Step 1 - `tools/glimmer/goldens.py`, `check-real` at the 12-20 bar.** Three changes, all in goldens.py:
- `REAL_BARS = {"real": 4.5e-2}` (was 1.5e-2). The previous job measured ref.py's floor on the real Q4_K slice
  at 2.94e-2 (512) / 3.49e-2 (3072) and showed it is inherent to a float64 reference against llama.cpp's Q8_K
  activation-quantised backend, not a defect (REPORT-gl0-1b-real-goldens.md). The ruling sets the bar above that
  floor; the comment at the constant records why.
- `check-real` now prints the measured floor per seam: a header line `"<stem>: measured floor per seam (rel =
  max|ref - llama| / max|llama|), bar <bar>"`, then one `"<stem> <seam> <rel>"` line per seam (unchanged), then
  the summary `"<stem>: N seams, worst floor <worst>, bar <bar> - PASS|FAIL"`. rc is still 1 on any breach.
- The goldens dir defaults to the plan-named destination with a scratch/ fallback: `REAL_GOLDENS =
  /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens` (read only - nothing in this job writes it) and
  `REAL_GOLDENS_FALLBACK = scratch/glimmer-goldens`, resolved by the new `real_goldens_dir()` (primary if its
  manifest.json is there, else fallback, else `FileNotFoundError`). `check-real --goldens` is now optional
  (default None -> `real_goldens_dir()`); `check_real()`'s `goldens_dir` parameter is likewise optional.

**Step 2 - `grade(seam, kernel_out)`, the helper later GL0 kernels grade against (goldens.py + test_grade.py).**
The ruling's two conditions, both inclusive (`<=`):
- `GRADE_REF_SLACK = 1.2` and `grade_pass(rel, ref_rel)` - the rule itself: PASS iff `rel <= REAL_BARS["real"]`
  (4.5e-2) AND `rel <= GRADE_REF_SLACK * ref_rel`. `rel` is the kernel's `max|kernel - golden| / max|golden|`;
  `ref_rel` is ref.py's own rel on that seam (the measured floor check-real prints). A kernel is never held to a
  tighter bar than the float64 reference itself.
- `grade(seam, kernel_out, goldens_dir=None, stem=None, ref_rels=None)` - the helper. It resolves the goldens dir
  (`real_goldens_dir()` by default), picks the stem (required when the manifest lists more than one `real-*` run,
  optional when there is exactly one), sha256-verifies and reads the golden's `llama.<seam>` record, takes ref.py's
  rel from `ref_rels` if given (e.g. from one check-real run) else computes it from the manifest's slice via
  `_ref_floor` (cached per `(goldens_dir, stem)` in `_REAL_FLOORS`, so a kernel job grading many seams runs ref.py
  once, not once per seam), and applies `grade_pass` with `rel = rel(kernel_out, golden)` - the golden is the
  denominator, exactly as in `compare()`/`check-real`. It reads only; it never writes the read-only goldens dir.

## Files written (path, size, sha256)

Tracked (committed):

| path | size (B) | sha256 |
|---|---|---|
| tools/glimmer/goldens.py | 27122 | 67486fac465e93e537cbf0c57bcd9d97dea1f303450395b6aa50c6de7f278c63 |
| tools/glimmer/test_grade.py | 10266 | 99be90b4ce22ea3eea0fec224966c43c17d4df58fe3d0f84f2b85bba4ee2c330 |
| BLOCKED.md | this commit | (this commit) |
| REPORT-gl0-1b-bar.md | this file | (this commit) |

Scratch (gitignored, on this box; not committed):

| path | what |
|---|---|
| scratch/verify_step1.py | the step-1 check-real verification driver (tiny model + committed tiny golden); see below |

No other file was touched. `serve/qfn_engine.py` was not edited. No lock/thread/spec/runtime surface changed -
this is additive glimmer tooling (two new functions + a constant + docstrings in goldens.py, one new test module).

## Tests run, with results

### The plan-named test (step 2) - `tools/glimmer/test_grade.py` - 12 tests, OK

CPU only, on a synthetic goldens dir under scratch/ with ref.py's rels injected - no /opt/llm, no real slice, no
real goldens, no GPU. `Ran 12 tests in 0.017s - OK`. Coverage:
- **Both arms of the rule** (`grade_pass`): PASS arm (rel under both conditions); FAIL-by-the-bar (rel > 4.5e-2
  even though under 1.2x ref); FAIL-by-the-slack (rel under the bar but > 1.2x ref, including ref_rel ~ 0 where
  only a bit-exact kernel passes); the inclusive boundaries (rel exactly at the bar, and rel exactly at
  1.2 x ref_rel, both PASS; one ulp past either flips to FAIL - deterministic, no machine-fragile rounding).
- **`grade()`'s plumbing**: rel is computed against the golden with the golden as the denominator (a 0.06 absolute
  offset on a max-3 golden is rel 0.02, not 0.06 - and the PASS/FAIL flips correctly as ref_rel varies); PASS and
  FAIL arms end-to-end against a synthetic golden; single-stem (no `stem=` needed); multi-stem (`stem=` required,
  an unknown stem raises); and the error paths - missing seam, golden sha256 mismatch, `ref_rels` missing the
  seam, and default-dir resolution (primary, else fallback, else `FileNotFoundError`, with primary-wins proven by
  giving the primary and fallback distinct seams).

### The step-1 verification - `scratch/verify_step1.py` (not committed) - all checks passed

`check-real` exercised end-to-end on CPU against the tiny F32 model + the committed tiny llama.cpp golden (a
real goldens-shaped manifest around them), since the real slice/goldens are not in this worktree:
- `REAL_BARS == {"real": 0.045}`, `GRADE_REF_SLACK == 1.2`.
- `real_goldens_dir()`: neither dir present -> `FileNotFoundError`; fallback present -> fallback; primary present
  -> primary (primary wins). (Monkeypatched to scratch dirs; /opt/llm never touched.)
- `check-real` on the tiny golden: **68 seams, worst floor 9.26e-07, bar 0.045 - PASS (rc 0)**; the per-seam
  "measured floor" header and one floor line per seam are printed. The 9.26e-07 worst equals the value GL0.1
  recorded for the tiny model, confirming the F32 path is unchanged by this job.
- FAIL path: with the bar pushed to 1e-9 (below the tiny floor), `check-real` returns **rc 1** and prints FAIL
  naming every seam - so the bar judgment and the rc are wired correctly in both directions.

### Not run, and why

- `test_fixtures.py`, `test_q4k_dequant.py`: not named by this plan (the instruction is to run only the test
  modules the plan names). They do not touch anything this job changed - `REAL_BARS`/`GRADE_REF_SLACK`/`grade`/
  `check_real`'s new default are read by neither, and `BARS["f32"]`/`compare`/`slice_model` are unchanged.
- The real-slice end-to-end run (`check-real` and `grade` against the goldens + slice under
  /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/): this worktree has neither the goldens (now at the read-only
  /opt/llm destination) nor the slice, and the worktree-only rule forbids reading /opt/llm. Left to the manager,
  exactly as the previous job left its real-slice run. The logic is verified above on the tiny model; the Q4_K
  numerics themselves were verified bit-equal in the previous job (gguf.q4_k_decode, ref.py's q8k_quant).

## HIP / CUDA syntax check - N/A for this job (resolved, not deferred)

This job's diff is pure Python - `tools/glimmer/goldens.py` and `tools/glimmer/test_grade.py`; no GPU/HIP/CUDA
source is added or changed - and the plan is explicitly "CPU only" (step 2). The HIP/CUDA syntax check validates
GPU sources; with no GPU sources in the diff there is nothing for this job to check. This is the same ground the
previous glimmer job recorded and its reviewer endorsed ("HIP/CUDA syntax check N/A for this job and not
deferred"), and MANAGER-NOTE.md:11 states it: "F2 (CUDA sm_75 / gfx1201 HIP): N/A for GL0.1 (no GPU sources);
they bind GL0.3+." It is recorded here so it is not silently dropped. It binds GL0.3+, the first job that adds
GPU sources. (For the record: the check command's toolchain paths are under /data/llm/toolchains, outside this
worktree, which the worktree-only rule forbids reading; the determination does not rest on that - a pure-Python
diff has no GPU sources to syntax-check.)

## The one blocked step - the push (see BLOCKED.md)

PLAN-gl0-1b-bar.md:6 ends step 2 with "push". The harness denies every `git push*` (opencode.json), so the push
cannot be run from this worktree; `git push -u origin saguaro/q1-gl0-1b-bar` was refused before it ran. This is
recorded in BLOCKED.md (the authoritative item), not deferred here. The manager pushes the branch
`saguaro/q1-gl0-1b-bar` (three commits ahead of base 0662fe03b: c278dd06f, a1f7cf609, + this REPORT/BLOCKED
commit), or allows `git push` for the job.

## Notes / open questions for the manager

1. **The referenced decisions file is not in this worktree.** PLAN-gl0-1b-bar.md:2 says to read
   `plans/arch-next/DECISIONS-ken-glimmer.md`, section "Manager ruling 12-20". There is no `plans/` directory
   here, and the file is not in this branch's history (on another branch, `DECISIONS-ken-glimmer.md` sits at the
   repo root and holds Ken's 12-19 answers, not a 12-20 ruling). The plan itself states the ruling in full - the
   4.5e-2 per-seam bar, the measured floor per seam, the default goldens path, and grade()'s two conditions
   (rel <= 4.5e-2 AND rel <= 1.2x ref.py's rel) - so the job was carried out from the plan's own text. If the
   12-20 ruling carries anything beyond those two steps, it is not reachable from this worktree; please confirm
   the plan's text is the whole ruling.
2. **`grade()`'s real-slice path is untested here by necessity.** `grade(seam, kernel_out)` with `ref_rels=None`
   computes ref.py's floor from the manifest's slice (`_ref_floor`), which needs the real slice under /opt/llm.
   That path mirrors `check_real`'s verified comparison (same `compare()` + `ref.Model` + golden-tokens drive),
   and the slice path/sha are read from the manifest exactly as `check_real` does; it is exercised by the manager
   with the real goldens + slice. The `ref_rels`-injected path (what a kernel job would use after one check-real
   run) is fully covered by test_grade.py.
3. **The previous job's two BLOCKED items are resolved.** The goldens now live at the plan-named
   /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/ (read only), and the bar was decided by the 12-20
   ruling (4.5e-2), which this job implements. BLOCKED.md now carries only the push.