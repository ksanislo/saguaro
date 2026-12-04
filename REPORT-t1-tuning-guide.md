# REPORT - T1: docs/TUNING.md, a tuning guide people (and their AI assistants) can follow

Branch saguaro/q1-t1-tuning-guide, base dev. Docs + one test module; no engine, no GPU touched.

## What changed

- **docs/TUNING.md (new, 165 lines)** - the guide, structured to be read beside a config and a `--report`:
  1. First: `--setup` / `--calibrate` (what it measures per engine family), `--bench` before/after each change,
     `--report` to share; one change at a time, repeat 3x for drift.
  2. By machine shape: several cards (`--prefill-pipe` calibrated - 1536 / 6144 on our 4x T4; split balance by
     FREE VRAM per card, the vision/embeddings card takes fewer layers, the log's `CUDA0 ... (budget ... free)`
     line and #1's 24/24 split leaving CUDA0 ~2 MiB free; T4 clock pinning - Hy4 7.6 -> 15.4 tok/s locked on
     4x T4, `nvidia-smi -lgc 1590,1590`; `--pcie-frac` and narrow slots, GLM's per-card `SAGUARO_GLM_CPU_LANE<n>`
     6/2 vs 4/4); CPU/RAM (pool flags, `SAGUARO_NUMA_POOL` / `SAGUARO_NUMA_PLACE`, #1's 15-of-24-cores pool with
     the NUMA pool off - "try and --bench"; AVX1/AVX2/AVX-512 fixed at build time; disk-bound when model > RAM
     (MiniMax 122 GB on 91 GB RAM: 6.1 tok/s, 12-03 survey); containers: cpuset, `--memory-limit-mib`, the
     nvidia-smi pid "Not Found" namespace note).
     One fast card: the 12-03 survey by engine (CPU-lane bound: QFN 42.5 / GLM 19.4 / DS4 12.9 / Ling 42.3 solo
     on the 9070 XT; a second chat does not add throughput there; batching helps where the card idles: Hy4 +46%,
     DS4 +34%, Ling-P40 +24%; the one-P40 numbers 33.2 / 44.0 / 27.3).
     Per arch: K1 defaults on by default (sm_75 series, sm_70 table), Pascal opt-in until measured (the setup's
     `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60`), power caps (#1's 2x P40 at 125 W kept 30.8 tok/s), RDNA4
     (`SAGUARO_GLM_PREFILL_FUSED` auto, `EXL3_WMMA_GFX12=1` opt-in), Apple.
  3. Several conversations: `"parallel"` per engine, 37.3 / 61.1 / 95.0 tok/s for 1/2/4 chats on 4x T4, the
     eight-row window, `--batch-groups`, priority and `SAGUARO_PRIORITY_IDLE_S`.
  4. Per engine (QFN, GLM, DeepSeek, MiniMax, Hy4, Ling, Inkling): 3-5 keys each with SETTINGS.md anchors.
  5. What not to touch: debug overrides of calibrated values, answer-changing switches, K/V below int8, the
     launcher's own names, the two dead switches.
  Manager note honoured throughout: every figure names its machine; the multi-P40 split is explicitly "we have
  never measured one - try and --bench, send a --report".
- **tools/test_tuning_doc.py (new)** - test_settings_doc.py style: every SAGUARO_*/MAYA_*/STRATA_* name in
  TUNING.md has a SETTINGS.md row; every `--flag` in TUNING.md is named in SETTINGS.md or is a real saguaro.py
  option; every SETTINGS/SETUP anchor link in TUNING.md lands on a real heading.
- **README.md** - "Tuning" added to the doc link line. **docs/SETUP.md** - the guide linked after the first
  run's `--calibrate` offer and in the `--calibrate` option row.

## Files

docs/TUNING.md (new), tools/test_tuning_doc.py (new), README.md, docs/SETUP.md.

## Commits (per section, as the plan asked)

- f38ee789a TUNING 1/4: first steps + several-cards + CPU/RAM
- 9dfc3916c TUNING 2/4: one fast card + per-arch + conversations + per-engine + don't-touch
- fb55034bd TUNING 3/4: tools/test_tuning_doc.py
- cf67700b0 TUNING 4/4: README + SETUP links
- 1d5121bba TUNING: cores-not-threads fix on the #1 row
- this report

## Tests run (CPU only, one module at a time)

- `python tools/test_tuning_doc.py` - 3 tests, OK (41 env names and 31 flags in the guide all verified; all
  anchor links land).
- `python tools/test_settings_doc.py` - 5 tests, OK (the plan's named style reference; untouched, still green).

No GPU: no engine or CUDA/HIP binaries run, no nvidia-smi. serve/qfn_engine.py untouched (no engine change was
needed, so no extract_qfn_engine.py run).

## GPU work left to the manager

Nothing to build or run for this change (docs + a file-matching test). If the guide's open claims are to be
verified on cards, they are: (1) on a multi-P40 box: the split-balance / `--prefill-pipe` / clock-pin levers
- `--bench` each and file a `--report` (the guide invites exactly this); (2) on the #1 2x P40 box:
`SAGUARO_NUMA_POOL` on and a wider `--pool-workers`, `--bench` both ways.

## Open questions

- The plan says `--calibrate` measures "--prefill-pipe b/a, CPU lane, GPU grouping". In code, QFN's
  `--calibrate` (saguaro.py `qfn_hardware_calibration` + tools/calibrate.py) measures `--pcie-frac`,
  `--spec-min-p`, `--pool-workers` and the drafter; the `--prefill-pipe` b/a is documented as calibration-
  measured (SETTINGS.md's `--prefill-pipe` row, tools/qfn_fit.py's comment) but I found no code path writing a
  measured b/a into a config - only the 4x T4 box's measured constants (1536 / 6144). The guide follows
  SETTINGS.md's wording; if the b/a sweep lives elsewhere, the row can be sharpened.
- "budget N free": read as the engine's per-card elastic-slot line `CUDA0 ... (budget ... free)` in MiB
  (engines/qfn/src/program/generate.cpp:14400); #1's exact log line is not in the worktree, so the guide says
  "about 2 MiB free" from the issue's "budget 2 free".
- Hy4's keys (`--tp`, `--chunk`, `--reserve-gb`, `HY4_HOT`) are documented in HY4-FLASH.md; SETTINGS.md carries
  `--tp` / `--chunk` / `--reserve-gb` only as MiniMax rows. The flag test passes on those names; the guide links
  HY4-FLASH.md for Hy4 itself.
- The flag test accepts `--report` (and friends) via saguaro.py's argparse: `--report` has no SETTINGS.md row,
  and it is the installer's command, not an engine setting.
