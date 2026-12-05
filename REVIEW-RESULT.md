VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - i5-quiet-check-container (issue #3)

Reviewed `git diff 43e74dacfd1219a81cd25ef7a83c954af942b057..HEAD` (commits 5acc7ed0e code + 9a5aa350d report)
against PLAN-i5-quiet-check-container.md and REPORT-i5-quiet-check-container.md. Changed files: tools/maya_bench.py,
tools/test_bench.py, REPORT-i5-quiet-check-container.md. The plan is carried out: container detection (all four
named checks, plus /.dockerenv), the requested host-pid wording, own-server recognition (psutil scan + VRAM match,
with the pid-file/port substitution explained in the report), tests. No legacy switch (owner rule kept).

## Findings

### Nits (no action needed to merge)

1. tools/test_bench.py:207 - the new container-wording test's skip guard checks the wrong pid: it skips on
   `/proc/255188` existing (copied from the issue #1 test at tools/test_bench.py:189) but the test itself uses
   pid 3785149, and `proc_said` reads `/proc/3785149/comm` first (tools/maya_bench.py:424). On a machine where
   pid 3785149 happens to exist while 255188 does not, the test runs and fails spuriously. The guard should
   check 3785149 (or both). Test-only flakiness, low probability.

2. tools/maya_bench.py:450-451 - the readings pre-parse guards with `re.match(r"\d", f[2])` (first character
   only) and then calls `int(f[2])`; a field like `"12x"` would raise ValueError. Unreachable in practice
   (machine_quiet builds these rows from `nvidia-smi ... memory.used --format=csv,noheader,nounits`, tools/
   maya_bench.py:565-570, which prints a number or `[N/A]` - the latter is excluded by the regex), but
   `re.fullmatch(r"\d+", f[2])` would make it airtight.

### Informational (accepted, noted)

3. tools/maya_bench.py:434-435 - the reason line nests parentheses: `GPU 0 is in use (pid N (a host pid: ...))`.
   Cosmetic; the inner wording is what the plan asked for.

4. tools/maya_bench.py:399 - `saguaro_here()` matches any cmdline part containing `serve.server` or an
   `ENGINE_NAME` (`saguaro-*`, `maya-metal`) anywhere - an unrelated process with such an argument (e.g. an
   editor opened on a file named serve.server) would count as "ours". The report (open question 3) states this
   is a wording heuristic, not a security control; the conservative VRAM match (VRAM_MATCH_MIB = 2048,
   tools/maya_bench.py:337) still gates the "our own Saguaro server" claim. Accepted.

5. tools/maya_bench.py:353 - `b"container=" in /proc/1/environ` is a substring test, so an environment value
   that happens to contain `container=` would false-positive. Negligible; the other four checks stand behind it.

6. tools/maya_bench.py:367-373 - the `_CONTAINER` cache is unlocked; two threads could both run `_detect_container()`.
   Idempotent (same answer, no side effects beyond the cached value), and the bench path is single-threaded.
   No lock is introduced anywhere in the diff, so no nested-acquire risk.

## Checklist

- Correctness: the `found_here` memo (tools/maya_bench.py:452,463-464) computes at most once per call
  (`None` sentinel, False is kept); `ours` is only True when `in_container()` AND `saguaro_here()` AND
  `vram_matches()`; `vram_matches` returns False on a missing/`N/A` figure (tools/maya_bench.py:407-410), so no
  over-claim. The verdict (GPU counts as busy) is unchanged - only the wording. `proc_said`'s `container`
  parameter (Linux caller) and `in_container()` (actually inside a container) are distinct concepts, correctly
  used and documented.
- Feature OFF unchanged: there is no switch (owner rule). Outside a container the old string is returned
  byte-identically (tools/maya_bench.py:436 == the pre-diff line); a visible pid still returns `pid N comm`
  (tools/maya_bench.py:427-428, unchanged); Windows (`container=False`) returns the bare pid+figure
  (tools/maya_bench.py:431-432, unchanged) and never reaches the container branch (found_here forced False at
  tools/maya_bench.py:464). The old issue #1 tests are kept and pinned to `in_container` False
  (tools/test_bench.py:196-205). No other caller of `proc_said`/`gpus_busy_nvidia` exists in the repo.
- Locks/threads/stdout: no locks, no threads, no new prints added; `_out` failures (missing
  systemd-detect-virt) degrade to "" -> not a container (tools/maya_bench.py:363-364, 491-495).
- Generated file: serve/qfn_engine.py and the rest of serve/ are untouched (`git diff --stat` over the range
  shows only the three files above).
- Tests exercise the change: tools/test_bench.py:208 (container wording, recognized/stranger/no-figures, full
  reason line), :234 (all five detection checks + absent systemd-detect-virt), :253 (decides-once caching),
  :261 (psutil scan: server, engine, nothing-of-ours, self-exclusion, no psutil), :287 (vram_matches). The
  mocks patch the module's own names, so the real functions run.
- Paths/secrets: the diff reads only runtime probes the plan names (/run/.containerenv, /.dockerenv,
  /proc/1/environ, /proc/self/cgroup, systemd-detect-virt); no repo-external path dependencies, no secrets,
  no tokens in the diff or commit messages.
- Commits: 5acc7ed0e touches only the two code files; 9a5aa350d only the report. No Co-Authored-By /
  Claude-Session / Assisted-by lines (trailers empty).

## Tests run by this review (CPU-only, one module at a time, venv python; no GPU anything)

- `tools.test_bench`: Ran 69 - OK (matches the report's claim).
- The plan's gate `tools/test_setup_*.py`, all 16 modules separately: amd 37 OK, buildlog 6 OK,
  download 2 OK, ds4 83 OK, hy4 35 OK, ik2 69 OK, intel 14 OK, ling 37 OK, memlock 9 OK, mm3 31 OK,
  qfn 169 OK (1 skipped), qwen4 97 OK, server_settings 6 OK, tui 25 OK, vswhere 10 OK - and dash 45 with 4
  FAILED. The dash failures (3 GraphModes braille-glyph + 1 Start tab-text) are PRE-EXISTING: verified by
  re-running `tools.test_setup_dash` at base 43e74dacf in a throwaway worktree under scratch/ (removed after):
  the 3 braille tests fail there in a full run and the tab-text test fails there in isolation - same 4,
  order/timing-sensitive, exactly as the report describes. Nothing in the diff (quiet-check wording in
  tools/maya_bench.py) can reach those tests' subject matter.
- No serve tests were touched, so none were run.

## GPU tests left to the manager (none run here)

- Reporter's box (2x Tesla P40, unprivileged LXC, no P2P): `./saguaro.sh --bench` with the Saguaro server up -
  the not-quiet reason should read `pid N (a host pid: our own Saguaro server, M MiB in use)`; and just after
  the server stopped (VRAM not yet freed) - the generic `a host pid: inside a container this may be Saguaro
  itself` wording.
- A container WITHOUT a Saguaro process (e.g. ComfyUI beside it): the generic host-pid wording must stand, and
  a stranger sharing the card must NOT be named "our own" (VRAM figures further apart than 2048 MiB).
- Bare-metal (non-container) Linux regression: wording exactly as before - `a process outside this container,
  pid N, M MiB in use` for an unseen pid, `pid N comm` for a visible one (issue #1 item 6).

## Verdict rationale

No correctness bugs found; the feature-off paths are byte-identical; the report's claims (test counts, the
dash failures being pre-existing on the base) were independently verified. The two nits are a test-guard pid
mismatch and a theoretical parse robustness point - neither blocks the merge.