# REPORT-pw1-p40-sweep-split - the issue #4 tester's P40 sweep: a layer-split config, explicit off arms, a Qwen4 switch list

Plan: PLAN-pw1-p40-sweep-split.md (GitHub issue #4 tester: 2x Tesla P40, Qwen4-35B-A3B Q8_0 only fits a layer
split). Base: saguaro/q1-pw1-p40-sweep-split from d9c95b3bc (CHANGELOG 1.3.4).
Run: unattended, CPU-only in this worktree - `bash -n`, the two sweep test modules and `--dry-run` on fake
configs. No GPU, no engine, no card touched; the card runs are listed for the manager below.

## What changed

The sweep refused a second card ("this sweep measures ONE card"), so the one config that actually needs it - a
layer split - could not be measured. And its off arm UNSET the switch, which on Pascal is not "off": the
`SAGUARO_SM61_DEFAULTS` table turns `SAGUARO_PATTN_SM60` ON for an sm_61 card (1.3.2, measured on the issue
#4 box), so an unset off arm took the default's 1 and both arms ran the switch. Both are fixed, and the switch
list is now chosen from the config's model.

### Step 1 - a split config sweeps as one unit (commit 57fc09954)

- tools/card_tests/p40_gpu_state.py: `is_split(st)` (:123) tells a one-card flat sample from a split's
  `{"<idx>": sample, ...}`; `state_sig(st)` (:130) joins the per-card signatures (`card0[...] & card1[...]`),
  so a pair drops out if ANY card of either run drifts (any card `None` => `None`); `max_clocks_by_card(st)`
  (:172) returns `{"": (sm, mem)}` for a flat sample and `{idx: (sm, mem)}` for a split; `fmt_state(st)` (:180)
  prints `card 0: ... | card 1: ...`. The flat (one-card) shape and signature are unchanged, so a one-card sweep
  reads exactly as before.
- tools/card_tests/p40_sweep.sh - the card guard (:898-930): reads the config's own `gpu` (a list, an int, or a
  string), requires EVERY card to be one nvidia-smi calls a P40 (`ALLOW_OTHER_GPU=1` for another sm_6x box) and,
  when the driver answers it, compute capability 6.x, so a split sweep is all-sm_6x; a card outside the config's
  list is never selected, measured or touched. It fills `GPU_INDEXES` / `GPU_NAMES` (`GPU_INDEX` / `GPU_NAME`
  stay the first card for the one-card path).
- gpu_state_json() (:1109) samples EVERY card for a split (one compact JSON line keyed by nvidia-smi index, what
  `p40_gpu_state.is_split()` reads back) and keeps the flat call for one card; `measure()` / `card_sample()`
  sample per card and a pair counts only when every card of both runs shares its state.
- lock_clocks() (:1002) / unlock_clocks() (:1041) loop `GPU_INDEXES`, giving `-lgc` / `-lmc` / `-rgc` / `-rmc`
  back on EVERY card of the split; the report's lock hint (:676) builds one `-lgc` / `-lmc` / `-rgc` line per
  card from `gs.max_clocks_by_card`.
- The plan's "cards (...)" line (:861-867) names the config's gpu and, for a split, says the split - not each
  card - is the unit under measurement and the table is per config.

### Step 2 - every arm sets its value explicitly; a no-op off arm is refused (commit 57fc09954)

- switch_off_value() (:281): the switch's DOCUMENTED off value, read off engines/qfn's own getenv sites and
  SETTINGS.md's Pascal rows - `SAGUARO_ADAPT_LAG=1` (unset or 1 keeps the tier in line), `SAGUARO_GDN_CHUNK=1`
  (the wmma path IS the default; `=2` is the FP32 FMA scan), the boolean-ish ones `0`, `SAGUARO_PATTN_SM60=0`
  (unset compiles off; the sm_6x table is what turns it on). Empty => the sweep does not document it, the caller
  assumes the boolean `0` and says so (a NOTE, :330).
- write_cfg() (:1132) off arm now sets `env[name] = offval` (:1164) EXPLICITLY - it no longer `pop`s the variable.
  This is the fix for the P40 off arm being really "on": an unset `SAGUARO_PATTN_SM60` on an sm_61 card takes the
  table's 1. run_one() (:1331) and warm_run() (:1375) compute the arm's own `off=$(switch_off_value "$name")`
  (`-` for the NOISE arm) and pass it through.
- build_switch_list() (:297): each spec's value is checked against its documented off value, and a spec whose off
  arm would set the SAME value is REFUSED (:332-337) - both arms would run the same code and the row would measure
  nothing. `SAGUARO_GDN_CHUNK=1` is that case (wmma is the default, `=1` selects it), so it joins no list and the
  check turns it away if a hand-written list or `--only` carries it; if every spec is refused the sweep exits 1
  (:341, "nothing to sweep").

### Step 3 - the config's model picks the switch list (commit 57fc09954)

- FLASH_NEXT_SWITCHES (:251, 13 members) and QWEN4_SWITCHES (:264, 16). The Qwen4 list is the Flash-Next stack
  plus the three rows Qwen4's own paths read: the Pascal Q8 rows `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60` (the
  packed Q8_0 kernel and the MTP drafter's Q8_0 projections) and the prompt MMQ path `SAGUARO_MMQ_DIRECT`. The
  decode / verify / expert-tier members stay in both because engines/qfn serves both models - the kernels are
  compiled per shape and dispatched at the launch site, so they act on Qwen4's paths too.
- MODEL_KIND (:822-833): `installer.family == "qwen4"` or a `model_name` naming Qwen4 => the Qwen4 list, else the
  Flash-Next list; `build_switch_list "$MODEL_KIND"` (:834) applies it and the plan names which list was chosen
  (:835). `SWITCHES=` / `--only` still override.
- What is Flash-Next-ONLY is in NEITHER list on purpose (the header says why): the K-quant expert-pack switches
  `SAGUARO_KQ_SPLIT` / `SAGUARO_EXPERT_V2K` / `SAGUARO_SM75_Q8ROWS1` (the Turing table's members, for
  Flash-Next's UD-Q4_K_XL / Q8_0 packs) and `SAGUARO_HC_Q8` (Qwen4's hyper-connection projections are the GGUF's
  own Q8_0 rows). `--prefill-pipe` is the split's ENGINE ARG (auto, or the measured ~500 on a 2x P40 box), not a
  switch: the sweep leaves it to the config and measures whatever the config runs.

### Step 4 - docs (commit c7febb7f8)

- The script header (:87-154): the two lists and how the model picks one, the explicit-off-arm rationale (the
  unset made the sm_61 off arm "on"), the refusal check, the Flash-Next-only set and the `--prefill-pipe` note,
  and the SPLIT paragraph (the config's own gpu, every card checked sm_6x, per-card state, one table per config).
- docs/TUNING.md: a "Measuring a switch on a split" bullet in "Several cards (a layer split)" (the section that
  already carries the issue #4 2x P40 figures), and the Pascal bullet no longer calls the `SAGUARO_SM61_DEFAULTS`
  table empty - it holds the measured `SAGUARO_PATTN_SM60`, on by default on sm_61 since 1.3.2 (matching
  SETTINGS.md:2355, which was already current).

## Tests run and their results

No GPU and no engine were touched; everything below is CPU-only in this worktree.

1. `bash -n tools/card_tests/p40_sweep.sh` - clean (the disk module's `test_sweep_script_is_bash_clean` also
   covers it).
2. `tools/test_p40_sweep_disk.py` - **13/13 OK**, including `test_sweep_script_is_bash_clean`,
   `test_default_out_is_the_cache_folder_outside_the_tree` (the `--dry-run` plan still carries `out: <dir>` for a
   `{}` config), the `--out-inside` refusal, session-folder cleanup and the space gate.
3. `tools/test_p40_sweep_report.py` - **5/5 OK**: `--report-only` over a synthetic runs.jsonl with FLAT one-card
   `gpu_state` still pairs and still prints the exact strings the module asserts (`0/2 same! 2 speed`,
   `off 2 + on 2`, `SEQUENCE ALTERNATION`, `RUN-ORDER BIAS`, the per-switch delta line), so the split work did
   not move the one-card report.
4. `--dry-run` smoke on three fake configs (scratch/pw1/): a Qwen4 split (`gpu: [0,1]`, family "qwen4") picks
   "the Qwen4 list" and prints `cards ...: 0,1 - a SPLIT: ...`; a Flash-Next config (`gpu: 0`) picks "the
   Flash-Next list" and prints `cards ...: 0`; an empty `{}` (the disk module's shape) picks the Flash-Next list
   and prints `cards ...: ?`. The no-op refusal was exercised too: `--only SAGUARO_GDN_CHUNK=1` prints the SKIP
   line and exits 1.

Not run here (rules): no GPU binary, no engine, no card. The split `gpu_state_json` shape
(`{"0": {...}, "1": {...}}`) and `p40_gpu_state.is_split()` / `state_sig()` / `max_clocks_by_card()` round-trip
were checked with standalone Python, not against a real multi-card engine run; the card runs below close that.

## GPU / card-machine tests for the manager (deliberately not run here)

1. The real 2x P40 split sweep on the issue #4 box: `CFG=<the split config> ./tools/card_tests/p40_sweep.sh`
   (config `gpu: [0, 1]`, Qwen4-35B-A3B Q8_0, `--layer-split`, the measured `--prefill-pipe`). This is the run
   the whole change is for - it exercises the card guard's all-sm_6x check on two real P40s, per-card
   `gpu_state_json` sampling, the per-card same-state pairing, and one table for the split. Read it with
   `--lock-clocks` only if the box is idle (it needs root and gives the clocks back with `-rgc` / `-rmc`).
2. `qsa_pattn_parity` - `SAGUARO_PATTN_SM60`'s identity target (the sweep runs it first when `QFN_BUILD=<dir>`
   names a build that has it), so the on arm's rows are vouched for bitwise rather than by greedy tokens alone.
   On the sm_61 card the table already turns `SAGUARO_PATTN_SM60` on, so this is the A/B that confirms the
   explicit off arm (`=0`) really differs from the default's on.
3. The pre-Turing build the Pascal-family switches need (SETTINGS.md:2347): an engines/qfn build whose
   `CMAKE_CUDA_ARCHITECTURES` names sm_60/61/70 (CUDA 12.x). Without it `SAGUARO_Q8_SM60` / `MTP_Q8_SM60` /
   `MMQ_DIRECT` have no kernel to switch and their rows are no-ops the identity gate should catch.
4. (Optional) the per-card `--lock-clocks` round-trip on the real split: confirm `-lgc` / `-lmc` land on BOTH
   cards and `-rgc` / `-rmc` give both back, and that the report's per-card lock hint names each card's max
   clocks.

## Open questions

1. Two docs outside the plan's scope now contradict the current state. docs/FEATURES.md:398 still calls
   `SM61_DEFAULTS` "nv_default_env()'s empty scaffold" and docs/DIVERGENCE.md:576-577 still says the P40 "has no
   defaults table of its own yet ... the empty `mj == 6 && mn == 1` entry", while SETTINGS.md:2355 and the fixed
   TUNING.md say the table holds the measured `SAGUARO_PATTN_SM60` (on by default since 1.3.2). The plan scoped
   docs to "docs/P40 or TUNING section", so these were left alone; they want a one-line follow-up each.
2. docs/DIVERGENCE.md:575 cites `ref/reports/REPORT-p40-batch.md:34`, a path that does not exist in this
   worktree (ref/ holds only unrelated files). Pre-existing and out of scope, but the citation is dangling here.
3. MODEL_KIND keys on `installer.family == "qwen4"` OR a `model_name` containing "qwen4"; a config that names
   neither (the disk module's `{}`, for one) falls back to the Flash-Next list. If the issue #4 tester's real
   Qwen4 config spells the family or model name differently, the list choice should be re-checked against it
   before the card run - the fallback is the Flash-Next list, which would under-sweep Qwen4 (no Q8 rows / MTP /
   MMQ_DIRECT).
4. The off-value table (switch_off_value) was read off engines/qfn's getenv sites and SETTINGS.md's Pascal rows,
   not off a running engine. An undocumented switch assumes off `0` (with a NOTE); if any swept switch's real
   off is not `0`, its off arm would be mis-set. Worth a spot-check against a real build's getenv during the
   manager's card run (the engine log names each switch that took effect).
5. The Qwen4 list is a SUPERSET of the Flash-Next list (13 + 3). The Flash-Next-only switches
   (`KQ_SPLIT`, `EXPERT_V2K`, `SM75_Q8ROWS1`, `HC_Q8`) are in neither list by design; if the tester ever wants
   to A/B those on a Flash-Next config they would have to be added to FLASH_NEXT_SWITCHES (the refusal check
   still guards a no-op off arm).
6. Nothing here ran against a real engine or GPU. The split state shape, the per-card pairing and the lock
   round-trip are verified only by `bash -n`, the two test modules (one-card shapes) and `--dry-run`; manager
   items 1-4 above are the first runs that exercise the split path end to end.