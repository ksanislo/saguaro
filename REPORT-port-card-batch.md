# REPORT-port-card-batch

PLAN-port-card-batch.md carried out: ONE card runner per host class so the manager can grade every
pending port branch quickly. Base: saguaro/dev (ec20e9978). Three commits, named paths, no attribution
lines: `b2d996b53` (the tool), `f768c01ac` (the tests + the one fix they caught), this report. The
report is force-added past the shared info/exclude that names REPORT-*.md - the house way the sibling
port branches set (cf. the memhold / basalt-sizing report commits: the run brief says commit the report,
the plan's line says never, the brief wins, and the PLAN stays uncommitted past its own exclude).

## What changed

Two new files, nothing else touched (serve/, engines/qfn/, serve/qfn_engine.py and the extractor all
untouched - `git diff --stat` over the two commits shows only the two new files):

* **tools/card_tests/port_batch.py** (new, ~860 lines) - the batch. Given `--host t4|amd|p40|mac`,
  `--config <model config JSON>` (read-only), `--base` (default saguaro/dev) and `--base-build`, it:
  1. **collects** every `saguaro/q1-port-*` branch from git alone (38 at this checkout; the branches
     live in other worktrees - their objects are what is read, no worktree of another task is touched):
     tip, verdict (REVIEW-RESULT's VERDICT line; a FIX-REPORT without its REVIEW = FIXED; a bare
     FIX-FIRST/BLOCKED verdict = BLOCKED and out; else UNREVIEWED), the tracked `scratch/*/run.sh`,
     the switches the branch's CODE adds (getenv / env / env_switch / `saguaro_env`'s prefixed form /
     cmake `option()`, with the REPORT/REVIEW/scratch texts excluded from the diff - basalt-sizing's
     report names five envs the port never touched), and the engine families the code touches.
  2. **grades per host class**: the tracked run.sh's host-classes section (the 12-07 rule) first, then
     `HOST_CLASSES_CURATED` (from each branch's REPORT/REVIEW - 25 branches have no tracked run.sh),
     then the default {t4, amd, p40} (+mac for a Metal port). Ports of another engine family than the
     config's are skipped for that config (serve/-touching ports grade against every engine -
     maya-941-metal's server half is host-wide). No-code ports (13 of 38: the audit / already-have
     branches whose diff is REPORT+REVIEW+run.sh only) get a NO-CODE row, nothing measured.
  3. **merges** the ports onto the base one by one with `git merge-tree --write-tree` chained through
     dangling commit-trees (objects only: no ref moved, no worktree, nothing checked out). A conflict
     confined to the report/review texts (every port force-adds its own REVIEW-RESULT.md / NOTICE.md)
     is MERGED-META and the chain carries on - the markers sit in files no build reads; a code-file
     conflict BLOCKS that port (today's two: glm-hc3-deadlock's `include/maya/hip_compat/cuda_runtime.h`
     against ds4-decode-graphs's, and strata-mtp-vram's `docs/SETTINGS.md` + `tools/test_settings_doc.py`
     against strata-c1-drafting's) and the rest merge on top; `--strict` stops at the first.
  4. **builds ONE engine with all the ports merged into a NEW dir**: `git archive` of the merged tree
     into `--out/src-merged`, built with the tree's own `tools/build.py` (t4 = cuda 75, amd = hip
     gfx1201, p40 = cuda 61, mac = metal). The base arm is the GIVEN `--base-build` (a production
     install is only read through, never written).
  5. **measures** per switch port: the switch's on/off arms INTERLEAVED `--reps` times (off, on, off,
     on at the default 2) on the ONE merged engine (the switch is an env, one build serves both arms,
     as the port run.sh scripts do). Per arm: decode tok/s solo, two chats, an 8K read - greedy,
     through cardrun.py's test copy (own port: the config's own port and the production ports (5812)
     are refused, an occupied port stops the run; own log, own session dir; the config read-only). The
     engine log's DONE line gives the exact decode_ms/prompt_ms (the c1json driver's protocol); wall
     time is the fallback, said per probe. Exactness: greedy identity across the arms' answer shas;
     the NUMERICS_CHANGING ports (each named by its report) are graded by KL instead (KL-OWED until
     the manager runs the gate). Ports WITHOUT a switch get ONE shared before/after A/B - base build
     vs merged build, run once, every switch-less port's row citing it (with one merged engine a
     switch-less port cannot be isolated from its neighbours; the plan says "one before/after A/B",
     and that is the one).
  6. **prints/updates PORT-RESULTS rows**: one row per port, POS/NEU/NEG with the numbers (decode
     tok/s off->on + delta %, the chats, the 8K read, the exactness word; NEU band `--speed-band`,
     default 2%). `--results FILE` replaces a `| task | host |`-keyed row or appends; without it the
     rows print to stdout only - the matrix (plans/q1/PORT-RESULTS.md) lives outside this repo, the
     manager merges the rows in. `--dry-run` prints the plan and runs nothing.

* **tools/card_tests/test_port_batch.py** (new, ~450 lines) - the plan's "tests for the plan/table
  logic (CPU)": 34 tests, no server, no card, no GPU. A synthetic repo under the worktree's
  git-ignored scratch/ (the house `_scratch_root` rule) for the git-facing logic (listing, verdicts,
  switch detection incl. the report-text exclusion and the prefixed `saguaro_env` form, the chained
  merge incl. the meta-conflict and strict cases, the export); the real repo for stable facts at this
  checkout (the 38-branch collection, the known verdicts/switches/classes/families, the dry-run main
  writing no run folder); the pure logic (interleaved arms, exactness modes, the band edges, the
  DONE parse, the arm figures, the row rendering, the results replace/append, the build lines, the
  port guard).

## Tests run and their results (all CPU-only, no GPU, no engine)

* `python3 -m unittest tools.card_tests.test_port_batch -v` - the plan-named module, run one at a
  time: first run 31/34 (three failures: two wrong test expectations - the first meta merge is clean
  MERGED, and a `_DIR`-suffixed name was invented mid-word - and one real tool gap: `arms_for()` did
  not refuse a no-code port); both fixed and the tool guarded; final run **34 OK** (~11-14 s), re-run
  green on the committed state.
* Dry-run smokes against the real 38 branches (the plan's `--dry-run prints the plan`):
  `--host t4` with configs/Hy4-Flash-Maya-S-IQ2_S.json (engine hy4: 1 switch port + maya-941-metal,
  21 other-engine skips) and configs/Inkling-2-Mini-UD-Q4_K_XL.json (engine ik2); `--host amd` (ik2);
  `--host mac` (hy4: maya-941-metal graded, the rest not-graded rows); `--host p40` (ik2: the
  `--backend cuda --arch 61` build line). Each printed the 13 NO-CODE rows, the merge statuses (the
  MERGED-META set and the two real BLOCKEDs), the owed-asset list and the export/build lines; the
  non-dry-run path with the assets owed exits 2 with the owed list, as designed.
* `py_compile` clean on both files.

## The manager's list (GPU / card-box work - none of it run here)

1. **The two BLOCKED merges**: glm-hc3-deadlock vs ds4-decode-graphs (`include/maya/hip_compat/cuda_runtime.h`)
   and strata-mtp-vram vs strata-c1-drafting (`docs/SETTINGS.md`, `tools/test_settings_doc.py`) - resolve
   them on a real merge (or `--except` the pair and grade the rest).
2. **The real builds**: the merged tree has never been compiled anywhere - the plan is verified
   structurally only. Per class: t4 (cuda 75), amd (hip gfx1201), p40 (cuda 61 - a CUDA 12.x toolkit;
   build.py refuses CUDA 13 for Pascal), mac (metal).
3. **A full real batch run per (host class, config)**: `--base-build` (the A/B's before) and a
   `--read8k` prompt asset are owed; a free port (`--port`, not 5812, not the config's).
4. **The KL gates** for the NUMERICS_CHANGING ports that carry code (basalt-gate-expf, gu-nt512,
   hip-int8-prefill, idx-fp16-rope-lazy, poly-draft-head, poly-hip-gdn-mma - poly-hip-gdn-scan is in
   the set but turned out no-code): the batch marks their rows KL-OWED; the KL run itself needs a card
   and the lead (tools/qfn/kl.py's shape).
5. **Verify the DONE-line assumption on a real box**: the batch reads the engine log's DONE line for
   the exact decode/prefill times under serve.server; if the server's engine log does not carry it the
   figures fall back to wall time and the rows say "wall" - the first real run settles it.
6. **The per-port run.sh gates** (the 13 branches that track one) where the manager wants per-port
   detail beyond the batch's standard protocol; the batch lists each port's run.sh in its rows.
7. **hy4-lend's TP refusal** (its own report's warning): the fleet's 4x T4 Hy4 config carries `--tp 4`
   and the lend gate refuses tensor parallel - the batch must not read that as a port failure; the
   gradeable shapes are the non-TP ones (a 4x T4 layer split, a single 9070 XT).

## Open questions

1. **The matrix's row shape**: plans/q1/PORT-RESULTS.md is outside this repo (unreadable from here by
   the run rules), so the row format is the tool's own (documented in its docstring: `| port | host |
   engine | switch | verdict | decode tok/s off->on (delta) | chats | 8K read tok/s off->on |
   exactness | run.sh | note |`). `--results` replaces/appends by the `| task | host |` key; if the
   manager's matrix keys differently, the key in `update_results()` is the one place to change.
2. **The curated tables** (`HOST_CLASSES_CURATED`, `NUMERICS_CHANGING`, `PRIMARY_SWITCH`) are
   best-effort readings of 25 branches' REPORT/REVIEW texts (the branches with no tracked run.sh) -
   worth a manager's eye against the matrix; `--switch`/`--exactness` override any entry without an
   edit. The multi-env ports (hy4-lend's LEND_* family, poly-basinkv's BASINKV_* knobs) toggle only
   their curated primary; the rest of their envs stay at default.
3. **Untracked run.sh scripts**: scratch/ is gitignored and most port branches leave their card script
   untracked in their own worktree (unreachable from here, and the run rules keep it that way). The
   batch collects the 13 tracked ones from git and runs its own standard protocol for the rest; if the
   manager wants the per-port scripts in the batch, they need committing (the branches' owners' call).
4. **The no-code ports' rows** say NO-CODE - the plan's "ports without a switch get one before/after
   A/B" was read as applying to ports WITH code but no switch; an audit port with no code at all has
   nothing to A/B (before == after by construction). If the manager wants the shared A/B rows to cover
   them too, the classification in `main()` is the place.
5. **basalt-memhold's maya-side half**: its diff touches both `src/platform/memory.cpp` (shared) and
   `engines/qfn/...` (qfn family); the family rule grades it against qfn only, so an hy4/glm config
   skips it although the maya-side hunk could touch those engines. Its own report says the port moves
   no arithmetic (bit-identical A/B by construction), so the risk is nil today; the rule is documented
   in `families_for()`'s docstring.

## Boundary disclosures

* No path outside the worktree read, listed or written (the matrix under /data/llm/logs was NOT read -
  the row format is the tool's own, open question 1). The port branches were read through this repo's
  own git objects only.
* The merge step (`git merge-tree --write-tree` + `git commit-tree`) wrote DANGLING objects into this
  repo's object store - no ref moved, no worktree created, nothing checked out; `git gc` reclaims them.
  The dry-runs and the test module's synthetic repos are the sources (the synthetic repos live under
  scratch/ and are removed with the test).
* No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi. The build/measurement
  layer exists but was never executed against a toolchain or a model here - it is the manager's list.
* `serve/qfn_engine.py` untouched (the source-plus-generator rule not engaged); `engines/qfn/`,
  `serve/` untouched.
* Scratch: the exploration probes (scratch/port-card-batch/probe_switches.py, probe_hosts.py) stayed
  untracked under gitignored scratch/ (the house model); no other temp files.
* Named-path commits (`git add` of the two named files only), no `git add -A`, no attribution lines.