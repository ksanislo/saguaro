# REPORT-spec-pipe-default-check - should spec_pipe be ON by default for two-card layer splits? (Ken 12-19, issue #17)

Base: `ba4dc3f9b` (1.4.0-beta.9). The job's three steps (PLAN-spec-pipe-default-check.md), done off-card:
the enable-condition read (step 1), the A/B card-run script for the manager (step 2), and the default flip
as its own merge-ready commit (step 3). No GPU work was done or needed for the analysis; the one card run
is owed to the manager and listed at the bottom. Commits: `794196217` (step 2, with step 1's finding in
its header), `1ef5b6d70` (step 3), this report's commit.

## Step 1 - the pipe's enable conditions, and what engages if the default flips

The gate (engines/qfn/src/program/generate.cpp:7366):

```cpp
const bool spec_pipe = spec_pipe_on && grouped && batch_mtp && n_groups == 2 && stages.size() == 1;
```

with `spec_pipe_on = sw.spec_pipe` (the config's "settings" block; settings.toml's default until step 3
flipped it), and the startup line at :7379-7393 saying `ACTIVE` or `not taken` with the first failed gate
named. The five conditions, in the order the line checks them:

1. **the setting on** - `spec_pipe` true in the config's "settings" block (default after step 3).
2. **grouped** (:7330) - `--batch > 0 && --batch_groups > 1 && !stages.empty()`: a layer split with the
   batch slots pipelined in two or more groups. One card (no split): refused here.
3. **--batch-mtp alive** (:7006-7041) - `--serve` turns it on for the slots (:7013), but on a split whose
   groups resolve above 1 it is DROPPED unless `SAGUARO_PIPED_MTP=1` is in the env (:7027's gate - the
   pipelined groups run no slot drafts otherwise); an explicit `--batch-groups 2` without that env is
   refused the same way ("it does not combine with --batch-groups ... yet"). The other preconditions:
   `--mtp` given, `--spec` 2 or more, `--serve`, each stage on its own GPU.
4. **exactly two groups** - the default `--batch-groups` on a split is auto: the most divisor of `--batch`
   up to one group per card (batch_groups.hpp's `auto_groups`). Two cards: at most 2 groups, and only when
   `--batch` is EVEN (an odd parallel gives 1 group -> not grouped -> not taken).
5. **exactly one stage pair** - `stages.size() == 1`: a two-card split (`--layer-split` with one later
   stage; mangonel's `"11,22,33"` is three later stages).

At runtime the pipe acts only while ONE conversation decodes alone (`active_total() == 1`, generate.cpp's
sp_pick block) - the multi-chat arms are the no-change control, as the issue's totals were.

**The engaging layout**: a two-card layer split, an EVEN `parallel` of 2+, `--mtp` + `--spec` 2+ in the
args, `SAGUARO_PIPED_MTP=1` in the env, one conversation decoding. That is the tester's 2x P40 shape and
exactly what bench/spec-pipe-ab's `check` refuses anything else for.

**The production configs in the tree** (tests/fixtures/live_configs/ - mangonel's is the verbatim live
copy; none carries a "settings" block, so the schema default would reach every one of them):

| host | config | shape | with the default flipped |
|---|---|---|---|
| mangonel | mangonel-qwen4-1m-x16 | 4x T4, `layer_split "11,22,33"` (three later stages), `parallel 16`, `SAGUARO_PIPED_MTP=1` | **never ACTIVE**: auto groups = 4 (16's largest divisor <= 4) and three later stages - the start line says "not taken - the split has more than two groups" |
| mortar | mortar-qwen4-hip | 1x RX 9070 XT, `parallel 2` | **never**: one card, no split - "not taken - the batch is not grouped over cards" |
| mortar | mortar-glm-turbo | GLM engine, `parallel: null` | **never**: not the Qwen engine at all (`--batch 1`) |
| Paul | paul-qwen4-2x512k | 1x P40 (`gpu [0]`), `parallel 2` | **never**: one card, no split |
| the Mac | mac-qwen4-metal | 1 Metal device, `parallel 2` | **never**: one device, no split |

So the flip turns the pipe ON for **no existing production config**; its whole reach is a two-card
layer-split config (a new box, Paul's P40 with a second card, mangonel's two-card arm). The one visible
change on the other hosts: every Qwen server logs one extra startup line, `spec_pipe is on but not taken -
<reason>` (the line prints whenever the setting is on, taken or not). Behaviour there is otherwise
byte-identical - the post-gate `spec_pipe` stays false, so the drafter sizing that reads it
(generate.cpp:7593-7599) is unchanged.

Step 1 changed no file on its own; the finding is carried in bench/spec-pipe-ab/run.sh's header and here.

## Step 2 - the A/B card-run script (commit 794196217)

`bench/spec-pipe-ab/run.sh` + `bench/spec-pipe-ab/spec_pipe_ab.py` - prepared here, run by the manager on
the card box. The protocol, per the plan:

- **one mangonel T4 pair** (same socket; the config names the two cards - the box's rule is the pair, and
  `check` refuses a config that is not a two-card split), **clock-locked** (`sudo nvidia-smi -lgc/-lmc` at
  the cards' maximums, given back per card on exit - `--no-lock-clocks` to skip, and the figures then
  carry no clock claim), **a fresh server per arm** (cardrun's test copy: its own engine log and session
  folder under `--out`, no api_key, `SAGUARO_TEST_EXE`'s build when named), **arms rotated** (odd rounds
  off-then-on, even on-then-off), **3 rounds** (`ROUNDS=` to change).
- **off vs on differ by the ONE settings key** - `settings.spec_pipe` false/true, off written EXPLICITLY
  (after the flip an unset key would mean ON) - with `SAGUARO_PIPED_MTP=1` over the env on both arms, so
  neither arm depends on the box's env. `spec_pipe_adapt` stays at its default on both arms (the tester's
  1.3.11 follow-up ran without it; the plan says off vs on, nothing else).
- **the loads** (the tester's set): decode 1 chat on code / file edit (1st send) / JSON / prose (512
  tokens each); writing at 30K and 60K context (filler prompts built to size through the server's
  /tokenize, deterministic, identical in both arms); 4 chats at once (the no-change control); prompt reads
  8K/32K. Every request greedy (`temperature 0`) with thinking off (`reasoning_effort: "none"`, which the
  server turns into the template's `enable_thinking false`). The tok/s figures are the ENGINE's own summary
  lines - p40_sweep.sh's parse, warm-up request waited for first. The 4-chats total is the engine's
  per-slot decode tok/s summed over the four done lines (wall fallback said when the lines are not all
  there).
- **the short set**: 100 questions (the plan's fallback - the tester's 620-question harness has no script
  in bench/; I searched), the tester's shape: weekday, 4-digit products, lookups in a 400-row table in the
  prompt, sums - built once with their expected answers (fixed seed, deterministic), asked one at a time
  greedily; `right` is counted, not eyeballed.
- **the output**: ONE table like the tester's (medians of the rounds, change %), behind the exactness gate
  - every answer byte-identical off vs on, every round, every short answer; a difference FAILS the run (the
  verdict words; a same-arm-differs-across-rounds note is said, not gated - the tester saw 1.3.11 without
  the pipe give two texts on a 30K prompt). The PASS/FAIL line rests on ACTIVE + windows started ahead +
  identical text; the speed column is the manager's decision input, not gated.

`check` refuses a config that would not log ACTIVE (not qfn / not two cards / odd or 1 parallel / no
--mtp / --spec < 2 / no SAGUARO_PIPED_MTP=1 / port held). `--dry-run` prints the schedule and the clock
commands and touches nothing.

## Step 3 - the default flip (commit 1ef5b6d70)

`default = true` in config/settings.toml's `[settings.spec_pipe]`, the entry's doc updated (the engaging
layout, the not-taken line, the tester's numbers as the lead, the A/B named as what the flip stands
behind), and the schema header's "every key seeded here keeps 1.3.10 behaviour" line naming the exception
(the pipe arrived in 1.3.11 - there is no 1.3.10 behaviour the flip breaks). The engine's mirror moved
with it: `KernelSwitches::spec_pipe` in engines/qfn/include/strata/core/kernel_settings.hpp defaults to
true - the struct's defaults ARE the schema's defaults for a config without the "settings" block
(settings_file.hpp's own words), so without this the flip would be a no-op for the engine. Header
syntax-checked (g++ -std=c++17 -fsyntax-only); no engine build was run (the manager's).

Docs: docs/SETTINGS.md's generated table regenerated (tools/gen_settings_doc.py; --check clean) and its
hand-written `SAGUARO_SPEC_PIPE` env row updated ("on by default since 1.4's default-check"). CHANGELOG:
a new "**Changed since beta.9**" line in the 1.4.0-beta section - the flip, the no-production-config
reach, the tester's numbers, and the note that it stands behind the A/B until its result. The two stale
"the key unset is the same arm: off by default" notes in tools/card_tests/spec_pipe_exact.py (its docstring
and arm_overrides) now say the off arm writes false explicitly because unset means ON - the tool's arms
already wrote both keys explicitly, so its behaviour is unchanged. tools/test_settings_schema.py's
EXPECTED_DEFAULTS and docstring carry the exception.

**Merge-ready, not merged**: the flip sits behind the A/B - the manager merges it (or reverts it with
`default = false` + the same doc edits) on the bench/spec-pipe-ab result.

## Tests run (CPU only) and results

The plan names no test module; I ran the ones that pin the files step 3 changed, one at a time, plus
CPU-only exercises of step 2's own scripts:

| what | result |
|---|---|
| `python -m unittest tools.test_settings_schema` (pins EXPECTED_DEFAULTS against settings.toml) | 45 OK |
| `python -m unittest tools.test_gen_settings_doc` (pins docs/SETTINGS.md's table against the schema) | OK |
| `python -m unittest tools.test_cfg7_completeness` (the key enumeration, spec_pipe among it) | 15 OK |
| `python -m unittest tools.test_spec_pipe_rollback` (pins spec_pipe_exact.py's arm_overrides - edited) | 19 OK |
| `python -m unittest serve.test_settings_load` (the engine-key/settings drift pin) | 14 OK |
| `python tools/gen_settings_doc.py --check` | clean |
| step 2's scripts: `bash -n run.sh`, `py_compile spec_pipe_ab.py`; `check` on a synthetic two-card config (ok) and a four-card config (refused, rc 1); `shortset` (100 questions, deterministic across builds; `right_of` spot-checked - a missing `answer_alt` used to match every answer, empty-string-in-string; fixed and re-checked); `table` on synthetic rounds (PASS shape, and the FAIL path with a differing answer + launched=0); `filler_sentences`' binary search against a mocked tokenizer; `run.sh --dry-run` on both configs | all as expected |

No engine build, no CUDA/HIP binary, no engine run, no nvidia-smi load (the plan's rule; the cards serve
other work). The engines/qfn C++ test `settings_file_test` was NOT run (it needs a cmake build): read
instead - it pins explicit values and the key set, never the switches' defaults, so the flip touches none
of its checks.

## The GPU list owed to the manager

1. **The engine rebuild** - kernel_settings.hpp's default changed: the CUDA (sm_75, sm_61) and HIP
   (gfx1201) builds of saguaro-qfn must be rebuilt before any card run measures the flip (a stale binary
   measures the old default). Never compiled here.
2. **The A/B itself** - `CFG=<a two-card T4-pair config> ./bench/spec-pipe-ab/run.sh` on mangonel (the
   plan's step 2 deliverable; 3 rounds x 2 arms x a fresh server each - plan the box's window for it,
   ~6 model loads plus the loads and the 100-question set per arm). The config needs the engaging shape
   (two cards, even parallel, --mtp, --spec 2+, SAGUARO_PIPED_MTP=1) - `check` says so at start.
3. **Optional, the exactness witness** - `tools/card_tests/spec_pipe_exact.py` on the same two-card config
   (the issue #17 port's own card check; its off arm already writes `spec_pipe false` explicitly, so it
   is flip-safe as it stands).
4. **The engines/qfn CPU ctest** (settings_file_test among it) on the next CI pass - owed by the rebuild
   in 1, not by anything done here.

## Open questions

- **The A/B's verdict** is the decision input the flip stands behind: if the T4 pair shows the P40's shape
  (text identical, a gain on the fast kinds, flat reads), the flip merges as it stands; if text ever
  differs, step 3's commit reverts cleanly (`default = false`, the same doc edits back).
- **The 620-question set**: no script exists in bench/ (the tester's harness lives on their box), so the
  A/B runs the plan's 100-question fallback. If the manager wants the full 620 shape, the tester offered
  to run "the same set" - their harness, not this tree's.
- **Odd parallels never get the pipe** on a two-card box (auto groups = 1; `--batch-groups 2` with an odd
  --batch is refused by the engine's divisibility check) - worth knowing if a two-card box ever runs an
  odd parallel and expects the pipe.
- **`SAGUARO_PIPED_MTP=1` is part of the engaging shape**, not of the flip: a two-card config without it
  logs "not taken - --batch-mtp is off ..." even with the setting on. The A/B's `check` warns; a production
  two-card config that wants the pipe needs the env key (mangonel's configs already carry it).
- **The extra startup line** on every non-engaging Qwen server ("spec_pipe is on but not taken - ...") is
  cosmetic but new on mortar / Paul / the Mac / mangonel after the flip; if it is noise for the logs'
  readers, the line could be quieted to debug-level in a follow-up (not done here - the plan did not ask,
  and spec_pipe_exact.py reads the line as its proof).