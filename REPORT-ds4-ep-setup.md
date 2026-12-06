# REPORT-ds4-ep-setup - the setup writes SAGUARO_DS4_EP=1 where it pays (no GPU touched)

Base: `saguaro/q1-ds4-ep-setup` at `0c4602e87` (int-134 merged with dev). Three commits of product change plus this
report. The plan's subject: EP (`SAGUARO_DS4_EP`, src/ds4, the 12-03 4x T4 figures - solo 12 -> 23, 2 chats 15.7 ->
26.4, 4 chats 16.9 -> 31 tok/s, a 32K read ~5 % slower) was set only in mangonel's hand configs; a stock `--setup`
for DeepSeek / ERNIE on a multi-GPU box never wrote it, so new installs missed it. Nothing was run on a GPU: the
change is Python + docs (no GPU code to build), every check CPU-only, and every card step is the manager's (list
below). No attribution lines.

## What changed, step by step (commits, oldest first)

1. `6e8ca4a45` - **the rule** (`saguaro.py`): `ds4_ep_pairs(pc, gguf, hip, env)` - the one rule. It returns
   `SAGUARO_DS4_EP_PAIRS` for the cards the setup chooses when the engine's own EP preconditions hold
   (`ep_reserve`, src/ds4/ds4_model.cu:17501), else `None` - and the writers then write `SAGUARO_DS4_EP=1` + the
   pairs (or nothing). What the rule checks, read off the engine's own check:
   - **cards paired**: two or more GPUs; the pairs are the cards in turn as the engine numbers them
     (`0:1,2:3` on four, `0:1` on two, an odd last card left without a partner - the engine skips a device no pair
     names). The ids are 0 .. n-1 because the server's `CUDA_VISIBLE_DEVICES` is the config's `gpu` list
     (serve/server.py `child_env`, with `CUDA_DEVICE_ORDER=PCI_BUS_ID`) - the engine's default pairs `0:1,2:3`
     would not fit two cards, so the setup writes the pairs it chooses rather than leaning on the default.
   - **GGUF pack**: the EXL3 quants are not GGUF packs and `ep_reserve` refuses a non-GGUF one (EP reads a GGUF's
     MXFP4 experts). ERNIE's pack is a GGUF's, so `write_config_ernie` takes the same rule.
   - **the engine's refusal list, as far as the config's env shows it** (`DS4_EP_REFUSALS`): `SAGUARO_DS4_HELPER`,
     `SAGUARO_DS4_TP_GGUF_UNEVEN` (the --tp interplay - the engine refuses EP beside it), `SAGUARO_DS4_RECENT`
     above 0 (the recent slots). A config carrying one of them on - from the config before or from `--env` - gets no
     EP written onto it, rather than a start the engine would refuse. An off value (`0`) does not refuse.
   - **AMD: no.** The engine's EP path builds for HIP (the X10 round's `check_hip_compat.py` was green on it), but
     it was never measured on an AMD card - the 12-03 figures are 4x T4 - and the module warm EP forces is a no-op
     on HIP (its kernel-registration interposer is `#if !defined(MAYA_USE_HIP)`, src/ds4/ds4_main.cpp:71/109), so
     the lazy-load deadlock EP's warm prevents is unvetted there. The setup leaves EP off on AMD, opt-in through the
     config's env as before. (Said in the test's note, the docs row and here - the plan's "say if HIP supports it".)
   - **expert room stays the engine's check**: the pool is `SAGUARO_DS4_EP_SHARE` of each card's expert room
     (`(free - keep_b) * vram_experts`), and the free VRAM at the load is the setup's to guess - a card short of
     room refuses at the load with the engine's own reason (`DS4_EP: no expert room on CUDA%d`). The two refusals
     the engine carries that the setup does not police (`SAGUARO_DS4_SYNC`, `SAGUARO_DS4_ASYNC_T < 16`) have no
     SETTINGS.md row and are left to the engine's load check (open question 3).
   Wired into `write_config_ds4` and `write_config_ernie` right after the env merge (the merged env - config before
   + `--env` - is what the refusal check reads), so a setup again re-pairs the cards it chooses now: the config
   before's `0:1,2:3` becomes `0:1` when the selection drops to two cards, and an `EP=0` the config before carried
   by hand is the setup's decision now. When the rule returns None the writers write nothing and drop nothing - the
   config before's keys stay (open question 1).
2. `dcc64d16a` - **the tests** (`tools/test_setup_ds4.py`, `ExpertParallel`, 9 cases): 4x T4 (GGUF) writes
   `SAGUARO_DS4_EP=1` + `SAGUARO_DS4_EP_PAIRS=0:1,2:3`; 2x T4 writes `0:1`; one card writes no EP; AMD writes no
   EP (the note says what was checked - HIP builds it, never measured there, the module-warm no-op); the EXL3
   quants write no EP; a refusal switch in the config before or via `--env` writes no EP while `0` does not refuse;
   a setup again re-pairs the cards chosen now (and a hand `EP=0` becomes the setup's `1`); an odd count pairs in
   turn (the rule on 3 and 5, the config on 3); ERNIE takes the same rule (two cards pair, one does not). The
   harness's `write()` starts each call a fresh setup (the config files unlinked first) - the first run caught the
   ERNIE one-card case reading the two-card call's config as the config before.
3. `8d2c78407` - **the docs row**: docs/SETTINGS.md's `SAGUARO_DS4_EP` row says the setup writes `1` with
   `SAGUARO_DS4_EP_PAIRS` for the cards chosen on a GGUF quant's install of two or more NVIDIA cards carrying none
   of the refused switches, and stays off on AMD (never measured on a card there) and on the EXL3 quants (not GGUF
   packs), opt-in as before; the `SAGUARO_DS4_EP_PAIRS` row says the pairs are the cards the setup chooses (the ids
   the engine numbers them, 0 .. n-1). docs/SETUP.md's DeepSeek section: on two or more NVIDIA cards a GGUF quant's
   setup also writes expert-parallel decode (the 4x T4 figures, a link to the SETTINGS.md row); one card or AMD:
   not written.

## Files

`saguaro.py` (+40: the rule's comment, `DS4_EP_REFUSALS`, `ds4_ep_pairs`, the two writers' insertions),
`tools/test_setup_ds4.py` (+109: `ExpertParallel`), `docs/SETTINGS.md` (the two EP rows), `docs/SETUP.md` (the
DeepSeek section's sentence). Nothing else: no engine source, no serve/, no generated file (the
`serve/qfn_engine.py` rule not engaged - no engine change at all).

## Tests run (CPU only, one module at a time, TMPDIR=scratch/tmp)

- `python -m unittest tools.test_setup_ds4` - the plan's module, run three times (after each step):
  - after step 1: **86 OK** (the change breaks no existing case - the old cases' configs are EXL3 or one card,
    where the rule writes nothing);
  - after step 2: **95 OK** (86 + the 9 new);
  - after step 3 (docs): **95 OK** again.
- `tools/test_settings_doc.py`'s name coverage - checked by reading and simulating its regexes, not run (the plan
  names `tools/test_setup_ds4.py` only, per the run instructions): every `SAGUARO_*` name `saguaro.py` reads has a
  row in docs/SETTINGS.md (the three refusal names at their rows 993 / 1477 / 1602, `SAGUARO_DS4_EP` /
  `_EP_PAIRS` at 986 / 988); the rule's writes are assignments (`env["SAGUARO_DS4_EP"] = "1"`), which its regexes
  do not read as name reads.
- No GPU code was built (the change is Python + docs; there is nothing to compile), no engine run, no nvidia-smi.

## Left for the manager (GPU - not run here)

1. A fresh `--setup` of a GGUF-quant DeepSeek on a multi-GPU NVIDIA box (mangonel's 4x T4 is the measured shape):
   the config carries `SAGUARO_DS4_EP=1` + `SAGUARO_DS4_EP_PAIRS=0:1,2:3`; the start loads past `ep_reserve` /
   `ep_check` / `ep_check_routed` (the log's `DS4_EP on: CUDA0 <-> CUDA1 ...` line) and answers. The same with a
   two-card selection (`--gpus 0,1`): `0:1`, loads.
2. The speed the stock config earns vs the hand config's: solo and n2/n4 decode against the 12-03 figures
   (12 -> 23, 15.7 -> 26.4, 16.9 -> 31 tok/s; a 32K read ~5 % slower), EP on vs `SAGUARO_DS4_EP=0` interleaved.
3. The setup-again path on mangonel's live hand config: re-running `--setup` on it keeps EP and re-pairs
   `0:1,2:3` in place (the rule overwrites the pairs with the cards chosen - here the same).
4. ERNIE + EP (the plan names ERNIE; the engine takes it - GGUF pack, its `--tp 1`): one load + a short prompt on
   a two-card box with the written config. Never measured with ERNIE (the 12-03 figures are DeepSeek's).
5. AMD (mortar's RX 9070 XT): a stock setup writes no EP (off as before - the assertion is the config's env). An
   opt-in `SAGUARO_DS4_EP=1` start there, if ever wanted, is the unmeasured arm (the module-warm no-op on HIP).
6. The EXL3 quant on a multi-GPU box: no EP written (the engine would refuse a non-GGUF pack).

## Open questions

1. **The rule never drops.** When its preconditions stop holding (a re-setup to one card, or to an EXL3 quant), a
   config-before's `SAGUARO_DS4_EP=1` + pairs stay - the engine then refuses the load with its own reason (the
   pairs name a device the engine does not have). Dropping user env was judged too surprising (the config-before's
   keys are what "a setup again keeps" means); the engine's load check is the arbiter. Should a re-setup that falls
   to one card drop the EP keys instead?
2. **Odd card counts** pair in turn and leave the last card unpaired - valid for the engine, but measured only on
   4x T4. Worth a card run, or should the rule refuse EP on an odd count?
3. **`SAGUARO_DS4_SYNC` / `SAGUARO_DS4_ASYNC_T < 16`** are EP refusals at the engine but carry no SETTINGS.md row;
   the setup does not police them (the engine refuses at the load with its reason). Add rows and police them, or
   leave to the engine?
4. **Expert room** is the engine's load-time check only (the setup cannot see the free VRAM there); a card short of
   room refuses the load. Should the setup estimate the room from `vram_gb` and say so at the setup?
5. **The CHANGELOG** line for this is owed at release/merge (the plan names the docs row only; the house leaves
   CHANGELOG to release time).

## Disclosures

- No GPU run of any kind (no CUDA/HIP test binaries, no engine, no nvidia-smi); the cards were not touched.
- Worktree only: nothing outside it was read, listed or written; temp files and command output under `scratch/`
  (`scratch/tmp` as TMPDIR for the test runs).
- This report is force-added past the shared `info/exclude` that names `REPORT-ds4-ep-setup.md` (the house way for
  the task's report and the operator's instruction to commit it); `PLAN-ds4-ep-setup.md` stays uncommitted per the
  house rule for the plan file.
- No attribution lines (no Co-Authored-By, Claude-Session or Assisted-by).
- `serve/qfn_engine.py` untouched (the extract rule not engaged - no engine source changed).