# FIX-REPORT - port-card-batch (fixes for REVIEW-RESULT.md, VERDICT: FIX-FIRST)

Every finding in REVIEW-RESULT.md is fixed except none - all eight (M1, M2, M3, L1, L2, N1, N2, N3)
are addressed, one named-path commit each, no attribution lines. The Observations the review marked
"no action owed" are left as the review classified them (noted at the bottom). The plan-named test
module `tools.card_tests.test_port_batch` was re-run after every fix: **42 OK** (from 34; +8 tests
pin the fixes). No GPU of any kind was run here - the measurement layer's card-box verification is the
manager's and is listed at the bottom.

Base of the fixes: `35d53adb0` (the review). Fixes: `5f47d8b6b` M1, `66987ba6f` M2, `c15792d2a` M3,
`f0fa5ad3d` L1, `9e9bbab6e` L2, `4339cbfa3` N1, `1f5ad3567` N2, `c3a3aac57` N3.

## Finding -> what changed

### M1 (MEDIUM) - the test module killed the shared tools CI step on a checkout without this repo's refs
**Fixed** (`5f47d8b6b`, tools/card_tests/test_port_batch.py). `TestRealRepo.setUpClass` now catches the
`SystemExit` that `collect()`/`resolve_base()` raise on a missing `saguaro/dev` and converts it to
`unittest.SkipTest`, and also skips when the checkout's `q1-port-*` set differs from what the tests pin
(fewer than 38 branches, or a named branch absent) - a fresh clone can resolve the ref yet find 0 port
branches, which would fail the pinned counts/verdicts. The class degrades to a SKIP on any checkout
without the prerequisites (the house skips on a missing prerequisite: test_alloc_recovery.py:114,
test_crash_trace_page_parity.py:83); the synthetic and pure-logic halves carry on everywhere, so CI's
`unittest discover -s tools` no longer dies rc=1 with no summary. Probe under scratch/fix (since removed):
a repo without the ref skips with the message, no SystemExit escapes setUpClass.

### M2 (MEDIUM) - merge-BLOCKED ports were measured on a tree WITHOUT their code and got clean rows
**Fixed** (`66987ba6f`, tools/card_tests/port_batch.py). After `merge_all`, the ports whose status is
`BLOCKED` are dropped from every group (switch_ports, noswitch, cmake_ports, other_engine - port_batch.py:754)
and rendered as `MERGE-BLOCKED` rows naming the conflicting file, so a conflict-blocked port is no longer
measured on the merged engine that lacks its code (strata-mtp-vram's false NEU "0.0%") and its no-switch
row no longer cites the shared A/B as if it were in the merged build (glm-hc3-deadlock's). This realises
merge_all's own docstring promise ("listed, skipped, its row says MERGE-BLOCKED"); the merge status now
reaches the row, not just stdout. Two synthetic tests run main()'s dry-run over a repo with a real content
conflict and pin: the blocked port's row says MERGE-BLOCKED with the file named and cites no shared A/B,
and the shared-A/B note lists exactly the merged no-switch ports.

### M3 (MEDIUM) - the engine-log DONE line never exists; the 8K-read figure was structurally dead
**Fixed** (`c15792d2a`, tools/card_tests/port_batch.py). The exact decode AND 8K-read figures now come from
the chat answer's `timings`, not the engine log. The review's diagnosis is confirmed against this tree:
serve/server.py spawns the engine with `stdout=PIPE` (the GEN/T/DONE protocol lives there, consumed
in-process into the engine's `last` by `_parse_done` at serve/server.py:2319) and logs only its stderr, and
the one stdout-to-log mirror (`_ik2_log`) carries ik2's stats lines alone - so `parse_done` returned None
for every family, decode silently fell to wall, and `read_tps` had NO fallback, leaving the plan-required
8K-read figure and the row's "8K read tok/s" column permanently empty. The fix reads where the timing
actually lands: the server already publishes its parsed `last` to a client - `request_timings()`
(serve/server.py:8043) builds llama.cpp-named timings from the engine's `last`, and `openai_collect`
carries them on the chat-completion answer (serve/server.py:8312 / :8479). New `probe_figures()`
(port_batch.py:519) reads `predicted_per_second` / `prompt_per_second` from the reply's `timings`
(recomputing from the `predicted_ms`/`predicted_n` and `prompt_ms`/`prompt_n` fields when the per-second
ones are absent), keeps the engine log's DONE line (`parse_done`) as the second source and wall time last,
said per probe (`src`); `read_tps` is only ever the read8k probe's. The module and `measure_arm` docstrings
now say where the times land. One new pure test pins the three-source order and the read8k-only read figure.
**Note for the manager:** this changes REPORT-port-card-batch.md item 5 - the batch no longer depends on the
engine log carrying a DONE line; on a real box the figure is exact when the answer carries `timings` (it
does whenever the engine keeps a clock) and falls to wall only for a clock-less engine. See the GPU list.

### L1 (LOW) - the final row dropped the --switch override
**Fixed** (`f0fa5ad3d`, tools/card_tests/port_batch.py). `port_row()` now takes `switch_over` and calls
`port_switch(p, switch_over)` (port_batch.py:636), so the finished row's switch column names the
`--switch task=ENV` override that was actually toggled, not the first detected env. The switch-port call
site threads it (port_batch.py:892); the shared A/B rows are no-switch ports, where no override can apply,
so they are unchanged. The existing row test now also pins the override appearing and the detected env not.

### L2 (LOW) - the "no merged tree" guard could never fire
**Fixed** (`9e9bbab6e`, tools/card_tests/port_batch.py). `merge_all` returns the BASE tree whenever nothing
merged (`acc=base_ref`, `merged_any` False -> `{"acc": None, "tree": <base tree>}`), so the tree is never
empty and the old `if not merges["tree"]` guard could not fire - with every graded port conflict-BLOCKED
the tool exported and built the base tree instead of dying with its own message. Both the real-run guard
(port_batch.py:829) and the dry-run's export line (port_batch.py:809) now key on `merges["acc"]`; the
dry-run prints "no port merged - nothing to build" when `acc` is None. A new test pins the underlying fact:
`merge_all` with nothing merged returns `acc=None` yet a non-empty base tree. (Compounds M2: with M2 the
all-blocked case has nothing to measure, and now the tool no longer builds for nothing.)

### N1 (NIT) - a modify/delete conflict blocked with no reason
**Fixed** (`4339cbfa3`, tools/card_tests/port_batch.py). merge_all's conflict-file regex matched the
content/add-add wording (`Merge conflict in <file>`) but not `CONFLICT (modify/delete): <file> deleted in
... and modified in ...` - verified against git 2.47.3 here: that line is on stdout, stderr is empty - so
`files` came back empty and the status read "BLOCKED: " with nothing after it (the port was still blocked,
the safe direction; only the reason was lost). The regex now also captures the modify/delete wording
(port_batch.py:365). A synthetic test (del1 deletes a.txt, mod1 modifies it) pins the block naming the file.

### N2 (NIT) - update_results seeded the header only when the file was absent
**Fixed** (`1f5ad3567`, tools/card_tests/port_batch.py). An existing but empty `--results` file (or one
written without a header) received bare rows with no ROW_HEAD above them - not a readable matrix.
`update_results` now seeds ROW_HEAD/ROW_SEP whenever the file carries no `| port | host |` header line
(port_batch.py:478), leaving an existing header untouched. A new test pins the empty-file case.

### N3 (NIT) - a typo'd --exactness mode KeyErrors after the measurement
**Fixed** (`c3a3aac57`, tools/card_tests/port_batch.py). `port_row` indexed `{"identity":..., "kl":...}`
with the raw override, so `--exactness task=typo` ran every arm, saved results.json, then died at the row
pass with a KeyError (data survived, but the run died at the last step, printing no rows and updating no
`--results`). main() now validates each `--exactness` mode against `("identity", "kl")` where it builds the
override map (port_batch.py:717), raising SystemExit with the offending spec BEFORE collect/merge/build/
measure - the review's "validate at parse time" option, which fails before a card-box run is wasted rather
than falling back silently. Two tests: a typo'd mode (and an empty one) is refused; a valid mode proceeds.

## Observations left as the review classified them ("no action owed")
* **--dry-run still runs merge_all** (dangling objects, gc-reclaimed): disclosed in the report, the tests
  assert "runs nothing" = no build/measure/run-folder. Left as disclosed.
* **The OFF arm unsets only the primary switch; the config's env section overrides the process env at the
  engine** (serve/server.py:3581-3583): the review called both "unlikely shapes; worth a line in the
  docstring" but filed them under "no action owed". Left untouched to stay inside the review's scope
  (findings + nits); flagged here so the manager can ask for the docstring line if wanted.
* **The plan's "every PASSED port branch"** is read as every `q1-port-*` minus review-BLOCKED (UNREVIEWED
  ports graded like any other): a defensible reading, noted by the review for the manager's eye. Left as is.

## The manager's GPU / card-box list (NONE run here - no GPU, no engine, no nvidia-smi)
The report's seven items stand; M3 changes item 5. Add before the first real run: land M1 before any push
(it is landed), and M2/M3 before the first real run (they are landed - the rows' verdicts and the 8K figure
are now correct or filled, not false or dead).

1. **The two BLOCKED merges**: glm-hc3-deadlock vs ds4-decode-graphs (`include/maya/hip_compat/cuda_runtime.h`)
   and strata-mtp-vram vs strata-c1-drafting (`docs/SETTINGS.md`, `tools/test_settings_doc.py`) - resolve
   them on a real merge (or `--except` the pair and grade the rest). With M2 these now render MERGE-BLOCKED
   rows instead of false measurements, but they are still unmerged.
2. **The real builds**: the merged tree has never been compiled anywhere - the plan is structural only.
   Per class: t4 (cuda 75), amd (hip gfx1201), p40 (cuda 61 - a CUDA 12.x toolkit), mac (metal).
3. **A full real batch run per (host class, config)**: `--base-build` (the A/B's before) and a `--read8k`
   prompt asset are owed; a free port (`--port`, not 5812, not the config's).
4. **The timing source on a real box (was REPORT item 5, changed by M3)**: confirm on a real card that the
   chat answer carries `timings` (serve/server.py's `request_timings` returns non-None for the engine), so
   the decode tok/s and the 8K-read tok/s fill from `predicted_per_second` / `prompt_per_second` rather than
   falling to wall / staying "-". The engine log's DONE line is no longer the source; if a family's engine
   keeps no clock the figure falls to wall and the row's note says "wall".
5. **The KL gates** for the NUMERICS_CHANGING ports that carry code (basalt-gate-expf, gu-nt512,
   hip-int8-prefill, idx-fp16-rope-lazy, poly-draft-head, poly-hip-gdn-mma): the batch marks their rows
   KL-OWED; the KL run needs a card and the lead (tools/qfn/kl.py's shape).
6. **The per-port run.sh gates** (the 13 branches that track one) where the manager wants per-port detail
   beyond the batch's standard protocol.
7. **hy4-lend's TP refusal** (its own report's warning): the fleet's 4x T4 Hy4 config carries `--tp 4` and
   the lend gate refuses tensor parallel - the batch must not read that as a port failure; the gradeable
   shapes are the non-TP ones.

## Boundaries of this fix run
* No GPU of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi. The only executions were the
  plan-named test module (`python3 -m unittest tools.card_tests.test_port_batch`, CPU only, re-run after
  each fix), `py_compile` on both files, and read-only git queries plus two local probes under gitignored
  scratch/ (the M1 SystemExit probe and the N1 modify/delete merge-tree probe, since removed).
* Stayed inside the worktree: relative paths only, no cd/cd .., no git stash, no pkill/pgrep -f, no
  sub-agents. Temp files and probe output lived under scratch/ (gitignored) and were cleaned.
* `serve/qfn_engine.py` untouched (the source-plus-generator rule not engaged); `serve/`, `engines/qfn/`
  and the extractor untouched - the fixes are local to the two new card-test files. Feature-OFF behaviour
  is byte-identical by construction (nothing imports the tool; the one cross-cutting effect was CI pick-up,
  M1, now fixed).
* Named-path commits (`git add` of the named files only), no `git add -A`, no attribution lines (0 matches
  over the range). This report is force-added past the shared info/exclude line that names FIX-REPORT.md
  (the house way the sibling port branches set, per the review's own boundary note).