# REPORT-g3-compare-parallel.md — the speed gate measures several conversations at once

Branch `saguaro/q1-g3-compare-parallel` on `saguaro/q1-int-14n` (`0bc232cfc`). Plan: PLAN-g3-compare-parallel.md
(found 12-20 by issue #30). CPU only throughout: no GPU, no engine, no card, no `nvidia-smi` load; the A/B's
orchestrators are exercised over fakes and the gate over recorded lines. The one build check run is the HIP syntax
check (compile-only, `-fsyntax-only`, no GPU) — see below. No engine / GPU source is touched (zero C++/HIP/CUDA
diff), so there is nothing for nvcc or the HIP targets to compile that this job changed.

The problem (issue #30): mangonel runs 16 places in production and issue #30 reports a per-row decode slowdown
1.3.13 -> 1.4 that grows with the rows. The speed gate — `saguaro.py --bench --compare B`, what tools/gate G3 and
`tools/p3_exit.py --only g3` run — measured one conversation at a time only: the several-at-once section
(`MB.parallel_section`, `--bench-parallel`) was skipped under `--compare` (the old saguaro.py ~8671 comment;
ref/p3-exit-mangonel-4.json's G3 rows carry no such line). The gate could not see a slowdown that only appears
with several conversations at once.

Commits, one per plan step (named paths, plain messages, no attribution lines):

| commit | step |
|---|---|
| `f8e183b3a` | 1 — `--bench --compare` runs the 1/2/4-at-once rounds for both builds |
| `60ecfff71` | 2 — the compare table and the G3 rows gain the "1 / 2 / 4 at once" arms |
| `5f63cc8e7` | 3 — the G3 coverage list marks the multi-chat arm measured |
| `7c1401dbf` | 4 — the tests (tools/test_maya_bench_compare.py) |
| (this one) | the report |

## What changed, per step

**Step 1 — the rounds run (`saguaro.py`).** `bench()` now computes `cfg_places = MB.parallel_places(cfg)` and,
for a `--compare`, plans the several-at-once rounds too when `--bench-parallel` is on **and the config has >= 2
places** (saguaro.py:8536, `elif parallel and compare and cfg_places >= 2`); under 2 places there is no second
conversation to measure, and `--bench-parallel off` skips them exactly as before. The plan and the places are
handed to `bench_compare()` (saguaro.py:8596), which passes `par=par_plan, cfg_places=cfg_places` into every
session's `MB.run_session` (saguaro.py:8740). The rounds therefore ride the solo rounds' own order
(`MB.round_order` — the build that opens a round alternates) and their own throwaway conversation folders
(`side_start`'s `*_SLOT_DIR` / `--session-dir` redirects), in the same engine session with the engine still warm —
the plan's "same round order, same throwaway conversations". `bench_compare`'s new `par_plan` / `cfg_places`
parameters default to `None` / `1`, so a caller that passes neither runs as before.

**Step 2 — the arms reach the table and the gate.**

- `tools/maya_bench.py`:
  - `parallel_summary(runs)` (maya_bench.py:1625) aggregates a side's rounds for the A/B: for every N its rounds
    measured, the **per-answer tok/s** — the median of every answer's own figure across the rounds, the per-row
    decode figure issue #30 reports — and the **engine total** (the median of the rounds' totals). A dead slot's
    `"failed: ..."` line contributes no figure. `{}` when no round measured any.
  - `parallel_size(runs)` (maya_bench.py:1644) — the prompts' token size the rounds measured (for the table's
    header).
  - `compare_line(...)` (maya_bench.py:1661) gains `par_a` / `par_b` and one `"N at once"` arm a N both builds
    measured: `"<n> at once <this> vs <other> <pct>% (total <this> vs <other> <pct>%)"`. The arm's judged figure
    (the `cand`/`base`/`pct` the gate reads) is the **per-answer** tok/s; the engine total rides alongside in
    parentheses. Without a plan the line is the old bytes (the new parameters default to `None`).
  - `parallel_compare_section(par_a, par_b, size)` (maya_bench.py:1680) renders the same for saguaro-bench.txt —
    one line a measured N, this build vs the other, per-answer and engine total. `[]` when neither side measured
    any (the section is absent, as the old compare's bytes).
- `saguaro.py`'s `bench_compare` aggregates (`par = {k: MB.parallel_summary(v) ...}`, saguaro.py:8763), adds the
  section to the bench table (saguaro.py:8781) and passes the two summaries to `compare_line`.
- `tools/gate/g3.py`: `LINE_RE` (g3.py:61) and `parse_lines` (g3.py:76) read the new arms — a `"<n> at once"`
  token becomes an `"N at once"` row whose `cand`/`base`/`pct` is the per-answer figure, carrying the engine
  total as `total_cand` / `total_base` / `total_pct`. The old `decode` / `<n>K` arms parse unchanged (the regex's
  alternatives and the optional `(total ...)` group are additive; the row keys the rule reads are the same).

The gate's `pass_rule` is untouched: it judges **every** parsed row by the same PERF-1 same-build noise band
(default 5 %), so the multi-chat arms are judged by the same rule as the solo rows, as the plan asks. A candidate
more than the tolerance slower per-answer at 2 or 4 at once now fails G3 and names the arm (verified in the tests
and by hand: `4 at once 13.0 vs 15.0 -13.3%` -> FAIL, worst arm named).

**Step 3 — the coverage list.** The G3 coverage list is `tools/gate/g3.py`'s `COVERAGE` — the only one in the
tree, and the one `tools/p3_exit.py`'s g3 check reports (its result JSON's `measure.coverage`; p3_exit.py's
docstring names it). It already carried `decode 2` / `decode 4` as `"measured"`, but attributed them to the solo
`--bench-parallel` section — the gate's `--compare` ran no such round, so the gate itself measured neither. With
steps 1-2 the A/B measures the several-at-once arms, so the attribution now names the gate's own A/B
(g3.py:50-51), and p3_exit.py's g3 row says the compare carries 1/2/4 at once and the coverage list marks the
multi-chat arm measured. **No status value changed** (both were already `"measured"`) — what changed is that the
claim is now true of the gate's invocation, not only of the solo one. (See "Decisions" below for why no value
flip was available.)

**Step 4 — the tests (`tools/test_maya_bench_compare.py`).** 15 new tests over the harness fakes tools/test_bench
already provides (a fake `run_session` stands in for the engine — no card, no engine process); the module's 16
old ones stay. `SeveralAtOnceArms` (parallel_summary / parallel_size / compare_line / parallel_compare_section),
`G3ReadsTheAtOnceArms` (the gate parses the new arms, the old ones still parse, a multi-chat slowdown beyond the
noise fails naming the arm, the coverage list marks decode 2/4 measured), `CompareRunsTheSeveralAtOnceRounds`
(the real `bench_compare` over fakes: with a plan every session's `run_session` gets it and the line + table carry
the arms; without one the sessions run as before and the line is the old bytes), `BenchPlansTheRoundsForAnAofB`
(the real `bench()`: a `--compare` gets a plan only when the config has >= 2 places and `--bench-parallel` is on).
The module imports its fakes from `test_bench` (`from test_bench import ...`), the suite's established pattern
(`test_nightly` <- `test_golden`, `test_stamp` <- `test_update_cli`, ...).

## Files

| file | change |
|---|---|
| `saguaro.py` | bench() plans the A/B's several-at-once rounds (>= 2 places, --bench-parallel on); bench_compare() rides them in every session, aggregates them, and reports them in the table + compare line |
| `tools/maya_bench.py` | `parallel_summary`, `parallel_size`, `compare_line`'s par arms, `parallel_compare_section` |
| `tools/gate/g3.py` | `LINE_RE` / `parse_lines` read the "N at once" arms (+ the engine total); COVERAGE attribution |
| `tools/p3_exit.py` | the g3 row's docstring: the compare carries 1/2/4 at once, the coverage list marks the multi-chat arm measured |
| `tools/test_maya_bench_compare.py` | 15 new tests (the module's 16 old ones kept) |

No file outside these five is touched. No engine, GPU, CUDA/HIP/Metal or spec source; `serve/qfn_engine.py` is
not touched (and needs no extract).

## Tests run, with results (CPU only, one at a time)

The venv has no pytest; `python -m unittest`. The plan's module first, then the old tests the changes could touch,
each on its own:

- `tools.test_maya_bench_compare` — **Ran 31, OK** (16 old + 15 new). Also runs as a script
  (`python tools/test_maya_bench_compare.py`, Ran 31, OK).
- `tools.test_bench` — **Ran 86, OK** (the --bench / --compare / several-at-once harness; the solo parallel
  section and the A/B's old bytes are pinned here and unchanged).
- `tools.gate.test_gate_fold` — **Ran 43, OK** (G3's compare-line parsing / pass rule / judge mode; the recorded
  sample line is the old format and still parses to three arms).
- `tools.gate.test_gate_run` — **Ran 71, OK** (the gate entry; G3 through run.py).
- `tools.test_p3_exit` — **Ran 37, OK** (the P3 exit's checks, guard and /metrics verdict; the g3 row's docstring
  change is text only).

`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **src/ 101 of 101, engines/qfn 82 of 82 HIP
compiles clean for gfx1201** — the task's build check, run as named. This job changes no HIP/CUDA source, so the
check confirms the tree's baseline rather than this diff; it is compile-only (`-fsyntax-only`, host and device
passes, no GPU, no link), so no card is touched. Nothing else that uses a GPU was run (no CUDA/HIP test binary, no
engine, no `nvidia-smi` load).

## Decisions and readings (for the manager)

- **The judged figure of an "N at once" arm is the per-answer tok/s.** Issue #30 is a *per-row* decode slowdown,
  so the arm the gate judges is each answer's own tok/s when N run together; the engine total is reported
  alongside (in the compare line's parentheses and the row's `total_*` fields) but is not separately judged. If the
  manager wants the engine total judged too, that is a small extension (a second row per N) — say so and it lands.
- **The per-answer figure includes the prompt read and queueing**, the way the solo several-at-once section has
  always measured it (`parallel_phase`: GEN line to end). Both builds are measured the same way, so the A/B is
  fair; it is not the pure-decode median (the `decode` arm), and the two are not meant to be read as equal.
- **Step 3 had no value to flip.** `COVERAGE["decode 2"]` / `["decode 4"]` were already `"measured"` (since
  a420f14aa), attributed to the solo `--bench-parallel` section. The gate's `--compare` never measured them, so
  the claim was true of the tool but not of the gate's invocation. Steps 1-2 make it true of the gate; step 3
  updates the attribution (and pins it with a test) rather than changing a status that was already `"measured"`.
  If the manager read the plan as expecting a `"partial"` -> `"measured"` flip, there was no `"partial"` to flip.
- **The rounds ride the solo session, not a separate one.** `run_session` runs the several-at-once rounds in the
  same engine session as the warm-up / decode / prompts (the engine still warm, the same throwaway conversation
  folder), which is what "same round order, same throwaway conversations" asks for and what the solo bench has
  always done. The exactness comparison is unchanged: the rounds' tokens are not added to a run's `tokens`, so
  `exact_verdict` still pairs the warm-up / decode / prompt answers only (as in the solo bench).
- **Card time grows.** Each of an A/B's sessions now also runs the 1/2/4-at-once rounds (256-token answers), so a
  2-round A/B measures four sessions' worth of several-at-once rounds on top of the solo rounds. That is the plan's
  intent (the gate must see the multi-chat figure), but the manager should expect the longer run on the card.
- **`--bench-parallel off` and a config under 2 places both skip the rounds**, as today; the bench table and the
  compare line keep their old bytes in those cases (pinned by tests).

## What the card checks must prove later (the manager's)

1. **The real A/B on a card** (mangonel, the production config with its >= 2 places): `saguaro.py --config <cfg>
   --bench --compare <baseline> --bench-rounds 2` actually runs the several-at-once rounds in every session and
   prints the "1 / 2 / 4 at once" arms in the compare line and the bench table — on a real engine speaking its own
   protocol (the rid / QFN-slot lines the fakes stand in for). The rounds' figures should be non-zero and the
   per-answer figure should fall as N grows (the shape issue #30 reports), if the slowdown is present in the pair.
2. **The G3 gate end to end on a card** (`tools/gate/run.py --gate G3 --host mangonel --config <cfg>
   --g3-baseline <prev>`): the GS checks pass on a clean stamped build, the compare runs with the rounds, and the
   gate's rows now include the multi-chat arms — a candidate slower beyond the tolerance per-answer at 2 or 4 at
   once fails G3 naming the arm. `tools/p3_exit.py <host> --g3-baseline <prev>` carries the same through the P3
   exit's g3 check.
3. **The judge mode on a recorded line** from such a run (`--g3-lines`): the new arms parse and the rule judges
   them (the CPU tests pin the parsing; a real recorded line confirms it end to end).

## Open questions

- None blocking. The one judgment call left to the manager is whether the engine total should be *judged* as well
  as reported (see "Decisions"); the per-answer figure — issue #30's per-row decode — is what the gate judges now.