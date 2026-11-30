# T2 (small) - tools/card_tests/p40_sweep.sh: the night-1 table was untrustworthy - the tool is fixed

PLAN: `PLAN-t2-p40-sweep-fixes.md`, evidence `ref/run1-table-and-runs.txt` (night 1's `TABLE.txt`, the run folder
listing, the head of `runs.jsonl`: 11 decode switches, PAIRS=2, CONTEXTS "0 8192", QFN GSQ-RCO IQ3_S, Tesla P40).
No GPU and no Paul-box access here: everything was tested with fake `runs.jsonl` files, a fake engine and a fake
`nvidia-smi` runner.

## 1. What was wrong

All three symptoms had two causes, and one of them caused two of the symptoms.

**a) One un-local loop variable: the pair label printed a pid, and the identity gate "recorded nothing".**
`cleanup()` ended with `for p in $(port_pids); do kill "$p"; done` and `p` was **not local**. `run_one` calls
`cleanup()` at the end of every arm, and the sweep's own loop is `for p in $(seq 1 "$PAIRS")` - so the first arm's
cleanup left `p` holding the killed engine child's **pid**, and the second arm of every pair started with that pid as
its pair number. Night 1's run folder shows exactly that shape: `engine-1-1-off.log` + `engine-1-1824531-on.log`,
`engine-0-1-off.log` + `engine-0-1928893-on.log` (pids 1824531, 1827390, 1831925, ... = one per run), and the head of
`runs.jsonl` carries `"pair": 1` next to `"pair": 1824531`. `report()` pairs on `pair`, so `on_id ∩ off_id` was empty
for every switch and the identity column printed `no runs` - **although every run had recorded an `ident` hash: the
field name, the probe path and the hash itself were all fine, only the pairing key was broken.** The same clobbering
made `already_ran()` miss those runs, so a resumed sweep redid them (why there are four logs per switch with PAIRS=2).

**b) The card ran the sweep in two clock states and the table could not see it.** The OFF arm is the engine unchanged
- both arms the same binary - and it measured 16.40, 21.40, 17.20, 16.70, 16.35, 17.25, 21.25, 17.10 tok/s across
switches: values cluster near ~11-13 and ~21, so the box is bimodal (clocks / power cap / throttle / a neighbour).
With PAIRS=2 that swing *was* every delta (FUSE_DECODE -47%, FUSE_WAIT +27%, ADAPT_LAG -22.7%, B6_MMVQ -23.8%) while
the NOISE arm quoted ±3.8% - a figure taken across the arm means, which is not a noise floor when the card moves.
`runs.jsonl` recorded nothing about the card, so nothing in the table could tell a switch from a state change.

## 2. What changed (one commit per step)

`348141150` **step 1 - the pair label and the identity gate.** `cleanup()` now takes `local p` (with a comment naming
the trap). `report()`'s identity column fails loud: `yes n/n` when every measured pair agrees, **`DIFFERS n/n`** plus
a section naming the pair and both hashes when they disagree, **`NO PAIR MATCH`** plus the on/off pair-key lists when
the two arms never share a pair number (night 1's damage, instead of the misleading `no runs`), and a run that
recorded no hash is no longer counted as identity evidence. The `identical` column is a fixed 20 so `pairs` still
lines up.

`06d146400` **step 2 - every run records the card's state.** New `tools/card_tests/p40_gpu_state.py`:
`sample(gpu)` asks nvidia-smi for one field per call (`clocks.sm`, `clocks.mem`, `clocks.max.sm`, `clocks.max.mem`,
`power.draw`, `power.limit`, `temperature.gpu`, `performance_state` (the pstate, by its query name) and six
`clocks_throttle_reasons.*`), because one combined `--query-gpu` dies as a whole on the first field the driver does
not know - a field that does not answer (that query is Volta+; the old tool spells the state `pstate`) lands in
`_unsupported` and never kills the run or the sweep. `run_one` samples the card before its server starts and passes
it to `measure()`, which samples once with the measured requests done and once at the end of the run - both hot
samples while the engine is still up, so they describe the state the tok/s belong to - and `runs.jsonl` gains
`"gpu_state": {"before": …, "during": …, "after": …}`. The same helper owns the **clock-state signature** two runs
are compared by: sm/mem clocks, max clocks, pstate, power limit and the throttle state; `power.draw` and
`temperature.gpu` are recorded but never compared (they move every run), an unanswered clock is `?` so it can never
match a real clock, and a run whose own two hot samples disagree is `DRIFT`.

`dadf446c0` **step 3 - the table measures the switch, not the card.** `report()` pairs the runs and a delta is now
the mean of the **pair** deltas over pairs whose two runs share a clock state; a `clock` column reports how many
pairs counted (`2/3 same 1 diff`, `0/1 same! 1 drift`, `no card state` for pre-fix lines, which still land in the
table but are not vouched for); the dropped pairs are printed with both states quoted; a switch whose same-state
pairs disagree in **sign** past the noise floor is marked `<== SIGN-SPLIT <columns>` with its per-pair deltas; the
noise floor is redefined as the largest same-state delta the NOISE arm itself measured (and if the NOISE arm's
arm-means disagree far more than its pairs do, the table says the card moved); every run's card state is printed with
a state letter (`state A` / `state B`), and the lock hint is printed with the card's own maximum clocks and index -
never applied. The absolute-means block is kept but labelled as what it is: every run whatever state it ran in.

`cbd4ae18c` **step 4 - `--warm` and `--lock-clocks`, both opt-in.** `--warm`: one throwaway load+decode before the
sweep and one before every pair (its own config, session and engine log, one short answer through the same server a
run uses), skipped when both arms of the pair are already in `runs.jsonl`; it never sets the switch it warms for and
its figures are dropped, so it cannot tilt a delta. `--lock-clocks`: `sudo nvidia-smi -lgc <max>,<max> -i <n>` (and
`-lmc` where the driver allows it) using the card's own `clocks.max.*`, and whatever it took is given back with
`-rgc`/`-rmc` on the EXIT path; a refusal is printed and the sweep carries on judging pairs on the state each run
recorded. Without the flag nothing about the card is ever written. The start/ready-wait moved from `run_one` into
`serve_start` so a warm-up run really is the same start a run gets, and the plan/`--dry-run` estimate counts the
warm loads (2 switches + NOISE, 2 pairs, `--warm`: 7 throwaway loads, 2.6 h).

`bca111c2d` **step 5 - the header.** Usage lines for `--warm` / `--lock-clocks`, the night-1 diagnosis written into
the header (so nobody re-reads a `no runs` column as "not measured"), what each run records and how the table uses
it, the promise that nvidia-smi is read but written only by `--lock-clocks`, and `--warm`'s cost.

## 3. Files

* `tools/card_tests/p40_sweep.sh` - modified: +504 / -47 lines over the five commits (the sampler wiring, the paired
  report, `--warm`, `--lock-clocks`, `serve_start`, the header and the closing notes).
* `tools/card_tests/p40_gpu_state.py` - new, 184 lines: the sampler, the readable line (`--show`), the maximum clocks
  hint (`--max-clocks <n>`), and the state signature (`state_sig` / `run_sig`) that sweep and report share, so a card
  state is read and compared in exactly one place.
* Nothing else in the repo was touched - `docs/SETTINGS.md` and `docs/DIVERGENCE.md` mention the sweep but the plan
  limits this change to the sweep and its helpers, and no engine, server or C++ file is involved (so
  `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` were not needed).
* Test material lives in `scratch/` (gitignored): `make_fake_runs.py`, `check_table.py`, `test_gpu_state.py`,
  `test_measure_block.py`, `check_python_blocks.py`, `check_local_vars.py`, `repro_pair_clobber.sh`.

## 4. Tests run, one at a time, and their results

```
/opt/llm/saguaro/.venv/bin/python tools/test_card_tools.py            7 tests OK
```
The repo's card-tools module - it is also the `bash -n` gate over every `tools/card_tests/*.sh`, including the
edited `p40_sweep.sh`, plus the `/health` readiness states.

```
/opt/llm/saguaro/.venv/bin/python scratch/make_fake_runs.py           3 fixtures written
/opt/llm/saguaro/.venv/bin/python scratch/check_table.py              18 checks, 0 failed
```
The fake `runs.jsonl` the plan asks for, read back through the real tool
(`CONTEXTS="0 8192" READ_CTX=8192 SWAP_URL= ./tools/card_tests/p40_sweep.sh --out scratch/<fixture> --report-only`):

* `scratch/fake-bimodal` - the night-1 shape (a card in two states). The same-state delta for `SAGUARO_FUSE_DECODE=1`
  reads **-0.3 %** where the arm-means read 17.88 → 15.13 (-15 %), its mismatched pair is dropped and named
  (`off [sm=995 mem=5445 … mask=0x0] / on [sm=557 mem=1000 … mask=0x4 reasons=hw_slowdown]`); `SAGUARO_SIDE_MIXER=2`
  is flagged **SIGN-SPLIT** (pair 1 `dec@0 +28.7 %`, pair 2 `dec@0 -9.2 %`); a run whose own hot samples disagree
  gives no delta (`0/1 same! 1 drift`); a pre-fix line still appears, marked `no card state`; the noise floor comes
  out of the NOISE arm's own same-state pairs (+0.8 %); every run's state is printed with a letter; the hint prints
  `sudo nvidia-smi -lgc 1000,1000 -i 1` from the recorded max clocks.
* `scratch/fake-nopair` - night 1's pair damage: **`NO PAIR MATCH`** (not `no runs`) with the pair keys listed
  (`on pairs [1824531, 2] / off pairs [1, 1827390]`).
* `scratch/fake-ident` - matching idents read `yes 2/2`, a differing pair reads **`DIFFERS 1/2`** and prints
  `on 77aa0b1c2d3e4f55 != off 58a48a2a1bbf4524`, and a KL switch keeps its own verdict line.

```
/opt/llm/saguaro/.venv/bin/python scratch/test_gpu_state.py           24 checks passed
```
Sampler and signature against a **fake nvidia-smi runner** (no card, nvidia-smi never executed): every field that
answers is recorded and a refused one lands in `_unsupported`; a dead sampler is one error line, not a crash;
`power.draw`/`temperature.gpu` cannot change a signature while clocks, max clocks, pstate, limit and a throttle
reason can; night 1's two modes get two signatures; an unanswered clock is `?`; `run_sig` uses the hot samples,
returns `DRIFT …` for a run whose own samples disagree and `None` for a pre-fix line.

```
/opt/llm/saguaro/.venv/bin/python scratch/test_measure_block.py       10 checks passed
```
The `measure()` heredoc, extracted from the script and run for real against a **fake engine** (a fake `/v1/models` +
`/v1/chat/completions` that appends the engine's own summary line after each answer) and a fake `p40_gpu_state`
module: it appends exactly one line, `pair` is a number, `dec_0` / `dec_8192` / `read_8192` come from the right
summary groups (16.4 / 21.3 / 271.2), `ident` is the hash of the three probe answers, `gpu_state.before` is the one
`run_one` handed over and `during` / `after` were sampled for the sweep's own card - i.e. the record the new report
reads is the record `measure()` writes.

```
bash scratch/repro_pair_clobber.sh                                   night 1's pattern reproduced
FIX_SH=1 bash scratch/repro_pair_clobber.sh                          fixed
```
With the old (un-local `p`) `cleanup`: `pair 1 / pair 1824531 / pair 2 / pair 1824531` - exactly night 1. With
`local p`: `pair 1 / pair 1 / pair 2 / pair 2`.

```
/opt/llm/saguaro/.venv/bin/python scratch/check_python_blocks.py      8 heredoc blocks compile
/opt/llm/saguaro/.venv/bin/python scratch/check_local_vars.py         17 functions, clean
```
`bash -n` only checks the bash; every `<<'PY'` block of the script is compiled separately (the report, measure,
write_cfg, the llama-swap gate, the probe writer, the resume check, the warm request). The second is the regression
guard for the bug class: run against `git show 348141150^:tools/card_tests/p40_sweep.sh` it reports
`cleanup() writes p without local`, and against the current file it reports nothing.

Not run (no card here): the sweep itself end to end. `--dry-run` was run (with a throwaway
`CFG=scratch/fake-cfg.json`), and `--check-only` with `SWAP_URL=` still prints its skip note and exits 0.

## 5. What night 1's own data now reads as

`--report-only` over night 1's `runs.jsonl` (its lines carry no card state, and their pair keys are pid/number
mismatches) gives `NO PAIR MATCH` on every switch and `no card state` in the clock column, i.e. the table now says
plainly that those rows are unvouchable rather than printing confident deltas. Night 1's numbers should not be used
for `nv_default_env()`'s `mj == 6 && mn == 1` entry: the switches need re-sweeping on the fixed tool, with the card
state recorded (and ideally `--warm`, or `--lock-clocks` if the manager will allow root).

## 6. Open questions

1. **Why is the box bimodal?** The fix only detects it. The recorded states will say on the next run (a throttle
   reason and a power cap show up in `clocks_throttle_reasons.*`, a neighbour job shows as identical clock states
   with different `draw`/`temp` - which the signature deliberately does not treat as a state change). If the two
   modes turn out to be *unrecorded* (equal clocks, equal pstate, equal limit, different speed), the signature needs
   another field - the next `runs.jsonl` will show that.
2. **Does Paul's driver answer `clocks_throttle_reasons.*` on a P40?** That query is Volta+; if the Pascal tool
   refuses it, the signature rests on sm/mem clocks + max clocks + pstate + power limit, and each record's
   `_unsupported` list will say so. Not observable from here.
3. **Is `-lmc` allowed on that Tesla?** `-lgc` usually is, `-lmc` often is not; the sweep prints which lock took and
   continues unlocked if refused. Someone with root has to try it once.
4. **Night 1's lost hours.** Nothing recovers the pid-labelled pair keys, so those runs cannot be re-paired even by
   hand: they must be redone (`FRESH=1`, or a fresh `--out`).
5. **`--warm` warms with the untouched environment** (a throwaway that set the switch would decide which arm starts
   hot). If the manager wants per-arm warming instead, that doubles the loads again and is a separate decision.
6. **`PAIRS=2` is too few now that the table shows it.** With same-state pairing, two pairs can leave one usable
   pair; the tool does not force a larger PAIRS, it only prints how many pairs a delta rests on. Whether to raise
   the default (still 5) is the manager's call.
