# Review result - S1 sweep-disk (PLAN-s1-sweep-disk / REPORT-s1-sweep-disk), diff ae090f7e..73e58559

MERGE-WITH-NITS

Diff touches exactly three files: tools/card_tests/p40_sweep.sh (+147/-6), tools/test_p40_sweep_disk.py (new, 208
lines), REPORT-s1-sweep-disk.md. serve/qfn_engine.py untouched and no engines/qfn/serve/server.py change, so no
generator run was owed - the generated-file rule is respected. No secrets; the only absolute paths are the
pre-existing PYTHON default (p40_sweep.sh:144) and the plan-mandated cache default (:140). All line citations in
the REPORT were checked against the file and are accurate.

## Tests (run here, one at a time, CPU only - no GPU, no server, no nvidia-smi)

- tools/test_p40_sweep_disk.py - 13 OK (scratch/review-test-disk.log)
- tools/test_p40_sweep_report.py - 5 OK (scratch/review-test-report.log)
- tools/test_card_tools.py - 7 OK (scratch/review-test-cardtools.log)

The new tests really exercise the shipped code: bash_fn() (test_p40_sweep_disk.py:38-42) extracts the functions by
name from p40_sweep.sh and runs them, the option parser is driven through the real script via --dry-run (which
exits at p40_sweep.sh:729, before the card guard), and space_gate is tested against the real df. The Ctrl-C test
(:132-141) reproduces the trap wiring and asserts rc 130 + folders gone. Good.

## What the plan asked, verified

1. Default OUT outside the tree (:140), install refusal walking the NAME (:179-206), --out-inside escape (:166) -
   present and tested; a plain checkout (saguaro.py, no saguaro-*.json - this worktree) stays allowed, which is
   what test_p40_sweep_report.py's `--out scratch/...` depends on (verified green).
2. Per-arm `rm -rf "$sess"` in run_one (:1129) and warm_run (:1162), both inside the scope of their `local sess`
   (:1117, :1151); sessions_cleanup_all (:792-799) in finish (:855-861); traps EXIT/INT/TERM (:862-864). The old
   `-mmin +10` line is gone. Nothing else in the script reads a session folder after its run (grep: only the
   header comment :109 and the cleanup itself), so the plan's "nothing reads it after" holds.
3. Gate before anything starts (:731-742, after the plan print, after the dry-run exit, before the card guard),
   one STOP line (:689), end-of-run byte count (:1214). CFG is required (:704-705) before session_size_estimate
   runs, so it never sees an empty path.
4. Locks/threads/stdout: no mutexes; the opt-in clock lock is untouched and unlock_clocks clears LOCK_DONE (:852),
   cleanup is guarded by serve.pid (:781), rm -rf is idempotent - so finish running twice (INT trap then EXIT
   trap) is safe, as the REPORT claims. No background stdout writers; the STOP line and the end line are single
   echoes. No interleaving risk.
5. "Feature OFF byte-identical": there is no flag - the plan mandates the change unconditionally; the old layout
   is still reachable via --out + --out-inside. N/A by design.

## Findings

MEDIUM
1. p40_sweep.sh:738-742 - the unknown-size fallback is TOTAL x 20 GB, not a flat 20 GB. The plan's wording
   ("arms x the session size the config can write, or 20 GB if unknown") reads as a flat 20 GB total; the
   implementation multiplies: the default 150-arm sweep demands 3 TB free whenever the config names no session
   folder, which would stop ordinary nightly runs on any normal box. The coder flagged this as an open question
   (REPORT:86-87) and the fail-safe direction is defensible after a 189 GB incident, but it is a deviation from
   the plan's wording and needs the manager's yes/no before the next night. (In practice the repo's own configs
   all name the folder via *_SLOT_DIR - configs/Hy4-Flash-Maya-S-IQ2_S.json, configs/Inkling-2-Mini-UD-Q4_K_XL*.json -
   so the estimate path, not the fallback, is what production hits.)

MINOR
2. p40_sweep.sh:199 runs before the --report-only/--check-only exits (:699-703), so READ-ONLY modes are refused
   too: `--report-only --out <folder inside an install>` exits 1 (reproduced here, rc=1). The manager's own
   follow-up list (REPORT:75-80) includes the lost runs still inside the install - reporting on them now needs
   --out-inside, which the header (:12-15) does not say. Harmless safety-wise, but document it or exempt the
   read-only modes.
3. Test gap: session_size_estimate's *_SLOT_DIR env branch (p40_sweep.sh:659-663) is never exercised -
   test_p40_sweep_disk.py:172 only builds the --session-dir-arg shape, yet every config in this repo uses the
   env shape. One more fake config would close it.
4. p40_sweep.sh:657 - `args[args.index("--session-dir") + 1]` raises IndexError when --session-dir is the last
   arg; the exception is outside the try (:652-654), so a Python traceback leaks to the sweep's stderr (reproduced;
   rc=1 and the 20 GB fallback still engage, so behaviour is correct, output is noisy).
5. p40_sweep.sh:1123-1129 - cleanup() (:780-790) only signals (kill, no wait) and run_one sleeps 5 s before
   `rm -rf "$sess"`; an engine still shutting down can recreate the folder after the rm. Not a leak at run end
   (sessions_cleanup_all at :860 catches it), but the per-arm guarantee is best-effort, not airtight.
6. p40_sweep.sh:140 under `set -u` (:131): with both XDG_CACHE_HOME and HOME unset the script dies with
   "HOME: unbound variable" at the OUT line. Edge case, ugly rather than wrong.
7. The timestamped default makes a forgotten `--out` on resume/`--report-only` silent: resume silently redoes
   everything in a fresh folder, report-only prints "(no runs yet in ...)". Documented at :12 and in the plan
   print, but it is a foot-gun the old fixed default did not have.
8. p40_sweep.sh:185-198 - out_in_install walks the NAME and never resolves symlinks: an --out that is a symlink
   (or whose leaf parent is one) pointing into an install passes the gate. Low risk for this harness.

NIT
9. p40_sweep.sh:741 - mkdir -p "$DIR" runs before the card guard, so a busy-card abort leaves an empty
   timestamped folder in the cache forever.
10. p40_sweep.sh:695-697 - if du fails, the end line prints "holds  bytes" (empty); pipefail does not abort
    (no set -e), so it is cosmetic.
11. session_size_estimate takes the FIRST *_SLOT_DIR key (:660-663) while write_cfg rewrites ALL of them (:929-931) -
    harmless for an estimate, worth knowing if a config ever carries two.

## Left-to-manager list (REPORT:73-80) - correct

Nothing GPU/production in it is runnable or owed here; the report rightly hands the 189 GB deletion, --check-only,
the install --dry-run and the short real sweep to the manager. Note finding 2 applies to any report-only look at
those lost install folders.
