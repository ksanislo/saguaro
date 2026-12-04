# REPORT-k3-bench-mtp-label.md (12-04)

Plan: PLAN-k3-bench-mtp-label.md - `--bench` named Qwen4's drafter wrongly ("MTP (Lamina)"); Lamina is
Qwen3.8-Flash-Next's trained draft layer, Qwen4 drafts with the model file's own MTP block. Name the drafter
from the config: Qwen4 -> its own MTP, QFN -> as now.
Base: dev (saguaro/dev), branch saguaro/q1-k3-bench-mtp-label. One commit for the fix + tests, plus this report.
No GPU anything: pure-Python string logic, CPU-only unit tests; no engine binary, no nvidia-smi, no CUDA/HIP build.

## What changed

### The drafter's name (commit a7060aa17)

The bench summary line (`saguaro.py` `bench_text`: "setup: ..., drafting: {drafting}") and the saved result line
(`bench_config_text`) both take `drafting` from one place: `MB.drafting_choice(...)` (tools/maya_bench.py), called
from `bench()` (saguaro.py:6402) and `bench_compare()` (saguaro.py:6560). `--report` carries `saguaro-bench.txt`,
so it shows the same string. That is the single source of the drafter's name for `--bench` / `--report`.

`drafting_choice`'s `family == "qfn"` branch named the drafter from the config's `--mtp`: CYBER-FROST's is
`<pack>/mtp` ("MTP (from the model's NextN block)"), **every other `--mtp` was called "MTP (Lamina)"**. Qwen4's
configs are family "qfn" too (one engine, saguaro-qfn), and a Qwen4 runtime/Mac config reads its GGUF in place
(`--native`, no `--pack`) with `--mtp N` (the model file's own MTP block, blk.40) or `--mtp FILE.gguf` (its Q8_0,
whose model file has no block: the drafter's own MTP GGUF). None of those is `<pack>/mtp`, so every Qwen4 run was
reported as "MTP (Lamina)" - the bug.

The branch now tells Qwen4 apart the way the rest of the code does (saguaro.py:5632: within family "qfn",
`--native` without `--pack` is Qwen4's runtime path; QFN proper always carries `--pack`, saguaro.py:9367) and names
the drafter from the config's `--mtp`:

* Qwen4 (`--native`, no `--pack`):
  * `--mtp N` (a number, e.g. `--mtp 3` on CUDA/HIP, `--mtp 1` on the Mac) -> **"MTP (the model's own block)"**;
  * `--mtp FILE.gguf` (Qwen4-35B-A3B Q8_0's separate MTP drafter) -> **"MTP (the model's own MTP file)"**;
* QFN (has `--pack`, or no `--native`): unchanged - `<pack>/mtp` -> "MTP (from the model's NextN block)",
  any other `--mtp` -> "MTP (Lamina)".

The engine's own INFO line (`mtp=1`, `mtp_max=1`) and the draft-acceptance share are untouched; only the name the
config's `--mtp` maps to changed. Qwen4 with drafting off (no `--mtp`, INFO `mtp=0`) still reads "no drafting".

## Files

* tools/maya_bench.py - `drafting_choice`: the `family == "qfn"` branch splits Qwen4 (runtime/Mac, `--native`
  without `--pack`) from QFN and names Qwen4's drafter from its `--mtp` (block vs its own MTP file). (+15/-4)
* tools/test_bench.py - one new test, `test_drafting_choice_qwen4_is_not_the_lamina_layer` (the Qwen4 runtime, Mac
  and Q8_0 configs and the drafting-off case; the existing QFN test `test_drafting_choice_qfn_names_the_drafter_the_
  config_loads` still covers CYBER-FROST and Lamina). (+19)

No change to saguaro.py's setup text: its Qwen4 setup already says "drafting with the MTP block" (saguaro.py:10125,
CUDA/HIP) / "one MTP draft a step (the model file's block)" (saguaro.py:10330, the Mac), its Qwen4 speed
calibration is already refused with its own message (saguaro.py:5232), and the Lamina wording in the setup is QFN's
own (saguaro.py:9656, 5236).

serve/ was searched too: the `--bench` / `--report` strings never come from it (the dashboard's "Copy report",
serve/server.py `report()`, prints the engine's INFO lines and the config's args, not the drafting summary), and
serve/models.py already tells Qwen4's drafter from QFN's (`qwen4_mtp` at serve/models.py:416 vs `qfn_mtp` at :408).
One adjacent mislabel lives there - see the open questions.

## Tests run (CPU-only) and their results

Run from the worktree with `/opt/llm/saguaro/.venv/bin/python`, one module at a time:

* `python -m unittest tools.test_bench -v` - **64 tests, OK** (2.4 s). Includes the new
  `test_drafting_choice_qwen4_is_not_the_lamina_layer` and the untouched QFN naming test. (test_bench.py is the
  bench module's own suite; no GPU, no network, mock engines.)
* `python -m unittest tools.test_qfn_calibrate -v` - **25 tests, OK** (0.2 s). Run because it also exercises
  `MB.drafting_choice` for QFN (`test_drafting_choice_reads_qfn_info_and_args`): the QFN branch's names are
  unchanged, so its CYBER-FROST / Lamina / `--mtp-max-t 1` assertions still pass.

No GPU tests were run (none were needed - the change is string logic). Left for the manager (all need a GPU + the
engine binary):

* `./saguaro.sh --config <installed Qwen4 config>.json --bench` (a Qwen4 runtime config, e.g.
  saguaro-qwen4-35b-a3b-ud-q4_k_xl.json): saguaro-bench.txt's "drafting:" line should now read "MTP (the model's
  own block)" (or "MTP (the model's own MTP file)" for a Q8_0 config), never "MTP (Lamina)".
* `./saguaro.sh --config <installed Qwen3.8-Flash-Next config>.json --bench` (a QFN config): unchanged -
  "MTP (Lamina)", or "MTP (from the model's NextN block)" for CYBER-FROST.

## Open questions

* **Detection is args-based, not installer-based.** `drafting_choice` receives only `args`/`env`/`engine_lines`, not
  the config, so it cannot read `installer.qwen4_model` or `arch: "qwen4exp"`; it uses `--native` without `--pack` -
  the same signal the codebase already uses to mean "Qwen4's runtime path, no pack" (saguaro.py:5632, and
  serve/models.py:237 `native_only`). A cleaner fix would pass a Qwen4-specific family (e.g. `setup_family(cfg)`,
  which returns "qwen4") from the two bench call sites and branch on that - but that touches saguaro.py's call sites
  and `setup_family` also returns "ernie" for ERNIE, a wider change than this issue needs. Kept local; flag if the
  manager prefers the family-based signal.
* **The dashboard's Drafting tooltip still says "Lamina MTP layer" for Qwen4** (serve/web/models.js:507, in
  `qfnFields`). Qwen4's server-reported `family` is "qfn" (serve/models.py `describe` -> `family_of`), so its model
  page routes through `qfnFields` and shows that generic QFN hint. It is the dashboard, not `--bench` / `--report` /
  the bench summary line, so it is outside this plan's scope - and the frontend cannot tell Qwen4 from QFN on
  `m.family` alone (both "qfn"); fixing it needs a new payload field or a client-side model-name check, plus the
  node frontend tests. Left for the manager; flagging so it is not lost.
* **Qwen4's separate MTP GGUF (Q8_0) gets its own name.** The plan said `Qwen4 -> "MTP (the model's own block)"`.
  Qwen4-35B-A3B Q8_0's model file has no MTP block (`mtp_in_file: false`); it drafts from a separate
  `mtp-Qwen4-35B-A3B-Q8_0.gguf`. Calling that "the model's own block" would be wrong, so `--mtp FILE.gguf` reads
  "MTP (the model's own MTP file)". If the manager wants one label for all Qwen4, say so and it collapses to
  "MTP (the model's own block)".
* **No CHANGELOG entry.** The plan did not name one and this is an unreleased-dev report-string fix; the 1.2.16
  section (CHANGELOG.md:22) is where a line would go if the manager wants it recorded.