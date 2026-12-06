# REVIEW-RESULT — the k4c card-proof branch (diff 22a0c55..HEAD) against PLAN-k4c-glm-hip-card.md and REPORT-k4c-glm-hip-card.md

Verdict: **FIX-FIRST** — one MEDIUM (M1, one line): the `--dry-run` path can kill an unrelated process holding
the batch's port, breaking the tool's own "nothing touched" contract on a box that serves production; the fix
should land before the manager runs the tool on mortar. Three nits (N1-N3), none blocking. The diff is two
files — `REPORT-k4c-glm-hip-card.md` and the new `tools/card_tests/k4c_glm_start_batch.sh` (mode 100755) —
and the report is honest about what it did and did not do: the plan's four steps are all mortar card work,
the branch carries none of the fix under test (it lives on `saguaro/q1-k4b-glm-hip-58-granules`), and the
batch was prepared as a tool and left to the manager. Every checkable claim in the report was re-verified
here (sections 3-4); all held.

## 1. Findings, by severity

### M1 (MEDIUM) — `--dry-run` can kill whatever holds `$PORT`; the cleanup sweep is the one action not guarded by `DRY`
`tools/card_tests/k4c_glm_start_batch.sh:84` — `for p in $(port_pids); do kill "$p" 2>/dev/null; done` runs
in `cleanup()` on EVERY exit, including `--dry-run`: the trap is armed at `:96` and the dry-run exits at
`:247` through it. The other two cleanup actions ARE guarded by `DRY` (`:85` the `systemctl start` restart,
`:86-88` the claim removal), so the unguarded sweep is an oversight, not a choice. Consequences on mortar:
a `--dry-run` pre-check — which the report sells as touching nothing (`REPORT-k4c-glm-hip-card.md:56-57`,
"without claiming, starting or stopping anything"; the script header `:30`, "nothing claimed, nothing
started") — kills any listener on `$PORT` (default 8097): a leftover engine from an earlier batch, or another
agent's service that holds the port under its own `CLAIM` line (the dry-run never consults
`/tmp/gpu-status` — the wait loop at `:250-253` sits AFTER the dry-run's exit). And because `STOPPED_PROD`
is 0 in a dry-run, the trap does NOT restart `saguaro` afterwards (`:85`), so a killed production or
claimed process stays down until someone notices. Reviewer note: reproducing the dry-run side-effect-free
required overriding `PORT` to an unused value (49152) precisely because of this. Severity MEDIUM not LOW:
the tool's whole design (fail-closed checks, EXIT trap, claim waiting) exists to make it safe to run
unattended on a shared production box, this hole breaks that contract in a way the docs explicitly deny,
and the house has blocked on a comparable tool defect before (the P40 review's M2, a lock leak that could
touch production cards, was FIX-FIRST). The fix is one line, e.g.
`if [ "$DRY" = 0 ]; then for p in $(port_pids); do kill "$p" 2>/dev/null; done; fi` (the trailing `true`
at `:89` keeps `set -e` content as ever). Real-run behaviour is correct as written — the sweep is the
intended backstop there, for an engine child outliving its launcher (`:91`).

### N1 (NIT) — the evidence file's "refused / sync / hip lines" section can never print `(none)`
`tools/card_tests/k4c_glm_start_batch.sh:204` — `grep -iE 'refus|hip [0-9]|hipDeviceSynchronize|error'
"$elog" 2>/dev/null | tail -20 || echo "(none)"`: the pipeline's exit status is `tail`'s (always 0), so the
`||` branch is dead and an empty match renders as a blank section. The sibling at `:202` (no pipe) does
print `(none)` correctly. Cosmetic — the evidence files are what the manager reads for a hung start, so a
blank section invites "was the grep run at all?" ambiguity.

### N2 (NIT, report accuracy) — the fail-closed rc claims overstate one case and mis-state two
`REPORT-k4c-glm-hip-card.md:55-56` — "a missing `CFG`/exe or a failed service stop fails closed (rc 2)":
verified, a missing `CFG`/`FIXED_EXE`/`BETA_EXE` each exits rc 2 with the named message
(`tools/card_tests/k4c_glm_start_batch.sh:69`, `:71`, `:72`, reproduced), but a failed
`sudo -n systemctl stop saguaro` (`:258`) exits under `set -e` with systemctl's OWN rc, not 2. The
fail-closed BEHAVIOUR does hold for a failed stop (the trap removes the claim, production was never
touched), so this is wording, not behaviour. And `REPORT-k4c-glm-hip-card.md:76` — "rc 2 / rc 1 with the
named message" for the two missing-file cases: both are rc 2 (reproduced); a dry-run on a missing exe only
warns and continues, rc 0 (`:74-75`).

### N3 (NIT) — no test module exercises the tool's logic; only the bash-clean sweep covers it
The diff adds no test, and the plan names no test module (the report says so plainly,
`REPORT-k4c-glm-hip-card.md:66-69`). The only automated coverage of the new tool is the `bash -n` sweep at
`tools/test_card_tools.py:88-91`, which globs `tools/card_tests/*.sh` (so it does cover the new script) —
but nothing exercises `write_cfg`'s surgery, the fail-closed paths, or `cleanup`. The house pattern has been
to add a CPU test module per review when a card tool grows (`health.sh` ← `tools/test_card_tools.py`; the
p40 sweep ← `tools/test_p40_sweep_split.py`, added as that review's NIT 7). Optional: a small CPU module
for the surgery + the rc-2 paths would be the house way; today the `--dry-run` (re-run here, section 3) is
the executable check, and with M1 fixed its dry-run claim becomes literally true.

## 2. Checked, clean (the brief's list)

- **Correctness bugs**: none beyond M1/N1. Walked the whole script: the config surgery matches
  `serve/server.py`'s actual interface — `exe` (`serve/server.py:35`, `:11118`, `:11651`), `port` (the
  launcher takes `--config` + `--port`, documented usage `serve/server.py:4`, exactly the tool's line
  `:151`), `log` (`:11105`, `:11584`, `:11600`), `args` (`:3294`), `env` (`:3365`), `api_key` (`:3762`,
  dropped by the surgery, `:121`); the engine really reads `SAGUARO_GLM_SLOT_DIR` (k4b
  `src/program/generate.cpp:1558`, default `<pack>/slots` — the surgery's rationale holds, and the sibling
  tool k4b `tools/card_tests/glm_pinned_start.sh:116` does the same). The claim wait loop (`:250-253`) is
  verbatim the house rule (`tools/ik2/claim.sh:4-5`). The health probe usage matches `health.sh`'s contract
  (always exit 0, `ready`/`loading`/`failed`; the dead-process case is the loop's own `kill -0`, `:160`).
  The port-held path (`:146-150`) records `HUNG-port` and keeps the batch going — right for a 12-start
  batch, and PASS still fails (`:292`). `set -eu` interactions in the loops/trap are handled (`|| nres=0`
  `:165`, the separated `local model` `:168-170`, cleanup's trailing `true` `:89`). The PASS gate
  (`:289-294`) counts OK rows and `hip 700` logs correctly.
- **Feature OFF unchanged**: by construction — the branch adds no runtime code; `serve/`, `engines/`,
  `src/` are absent from the diff (`git diff --name-only 22a0c55..HEAD` = the two files only). The tool is
  opt-in, run by hand on mortar. `serve/qfn_engine.py` untouched, so nothing is owed to
  `tools/saguaro/extract_qfn_engine.py` (the report says the same, `REPORT-k4c-glm-hip-card.md:61-62`).
- **Locks / threads / stdout interleaving**: N/A — no C++/Python concurrency change on this branch; the
  tool is sequential bash. (The fix under test, k4b's stateless grant path, was reviewed on its own branch.)
- **Generated file**: not touched (above).
- **No paths outside the repo, no secrets**: the diff's outside paths (`/tmp/gpu-status`, `/opt/llm/*`,
  `~/scratch/cardbatch/logs` in a comment) are the plan's own design and the house pattern (`claim.sh`);
  the tool writes only under `OUT` (default `scratch/`, gitignored `.gitignore:22`) plus `/tmp/gpu-status`
  during a REAL run on mortar. Secret scan of the diff: the only `api_key` mentions are the pop logic and
  docs; the dummy key in `scratch/k4c-dryrun/cfg.json` never entered git.
- **Tests that really exercise the change**: see N3. The plan names no test module, so none were run by the
  coder (consistent with the brief's run limit); this review re-ran the tool's own CPU-only checks instead
  (section 3) and they reproduce.
- **Report citations**: all verified — merge-base `903ab2c9e` ✓; k4b tip `efa9adb74` ✓;
  `kGlmVmmGrantChunkGranules = 32` and `glm_vmm_grant_plan` (k4b `src/core/glm_memory.hpp:433`, `:447`) ✓;
  the plan use (k4b `src/core/glm_multi.cu:283`) ✓; `SAGUARO_GLM_VMM_DEBUG` getenv (`:197`) and the
  reservation line (`:219-220`) ✓; `check_vmm_grant_plan` (k4b `tests/glm_memory_test.cpp:226`, called
  `:342`) ✓; k4's synced-fill guard `39412f6f4` merged as `c85064220` ✓; k4b's diff touches no `serve/` or
  `engines/` file (0 files vs the merge-base) — so the report's "the pairing is consistent" claim holds ✓;
  the 12-05 numbers in the script header (0/2 fixed, 0/3 unfixed) match `REPORT-k4b-glm-hip-58-granules.md:11-13` ✓.
- **Commits**: three (`5609fffe7`, `8be3c2d4a`, `876d2fb84`), author Ken Sanislo, no Co-Authored-By /
  Claude-Session / Assisted-by lines (scanned), messages match the house style and the report.

## 3. Checks re-run here (CPU only, inside the worktree, nothing GPU)

| check | result |
|---|---|
| `bash -n` on the tool and on `health.sh` | clean |
| `--dry-run`, config WITH a slot dir (`scratch/k4c-dryrun/cfg.json`, unused `PORT=49152`, out `scratch/review-k4c-dry/`) | rc 0; asserted: `exe` at the candidate, `port` moved, per-start log, `SAGUARO_GLM_SLOT_DIR` moved under OUT, `SAGUARO_GLM_VMM_DEBUG=1`, `api_key` dropped, `args` untouched |
| `--dry-run`, config WITHOUT a slot dir (`scratch/k4c-dryrun/cfg2.json`) | rc 0; `SAGUARO_GLM_SLOT_DIR` added under OUT |
| missing `CFG` / missing `FIXED_EXE` / missing `BETA_EXE` (real mode) | rc 2 / rc 2 / rc 2, named messages, exits before the claim — nothing touched; `git status` clean after |
| dry-run reproduction safety note | the reviewer had to override `PORT` to an unused value because of M1 — with the default 8097 the dry-run's cleanup would have swept that port |

No GPU, no engine, no server, nothing outside the worktree was read, listed or written; the only files
created are under `scratch/` (gitignored). No test module was run — the plan names none (N3).

## 4. Left to the manager (the GPU/card work — the plan's steps, unchanged)

The report's §5 list stands complete and in the plan's order: (1) build the k4b tip `efa9adb74`
`saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c`; (2) the CUDA GLM build from the same tip;
(3) the batch itself via `tools/card_tests/k4c_glm_start_batch.sh` — **after M1's one-line fix lands**,
running `--dry-run` first; (4) `tools/check_hip_compat.py` and `tools/check_pre75.py` on the k4b checkout;
(5) fill `REPORT-k4c-glm-hip-card.md` §6's table from `OUT/summary.txt` and the two dmesg files. The
report's §7 open questions (the `BETA_EXE` path, the config's other install paths, the `ASK_MAX_TOKENS`
headroom, dmesg readability, the cap's headroom) are honest and stay open. None of it was run here.

## 5. What a merge needs

M1's one-line guard (then the branch is mergeable as-is; N1-N3 at the manager's discretion — N1 is a
two-character fix worth folding into M1's commit, N2 is a two-word report correction, N3 is optional).