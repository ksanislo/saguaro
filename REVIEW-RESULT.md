# Review of D1 (Hy4-Flash on AMD docs) - `git diff 50582ac95..bcc8d6493` vs PLAN/REPORT-d1-hy4-amd-docs.md

MERGE-WITH-NITS - every plan item lands, the four named tests pass as reported (39/7/35/35), no behaviour, flag,
engine or generated-file change; the nits are two column/footnote wording mismatches and two untested-but-honest
wording calls.

## Verified (no findings)

- Plan coverage: docs/AMD_SAGUARO.md:13 (Hy4 row only), docs/MODELS.md:33 (row) + :211 (Maya-S "Runs on" line),
  docs/SPEEDS.md:11 (`**17.3** / 445` + Maya-S IQ2_S sub, the neighbours' format, no `~` - correct, the page's `~`
  is for model-page figures, docs/SPEEDS.md:16), docs/BENCHMARKS.md:28 (no dedicated AMD table exists, the
  Measured-on-Saguaro machine rows are it; the inline "(Saguaro 1.2.5)" matches the M2 Max row's pattern, :30),
  serve/model_pull.py:200-202 (the fit line serve/test_new_engines_ui.py:353-354 pins), saguaro.py:8995-9002
  (hy4_about). The report's open Q1 checks out: serve/models.py carries no such fit line.
- The plan's hard rules hold: DeepSeek's and MiniMax's "not yet run on an AMD GPU" rows are untouched
  (docs/AMD_SAGUARO.md:11-12, docs/MODELS.md:31-32, docs/SETUP.md:12/93, saguaro.py:12); `HY4_AMD_RECOMMENDED`
  is unchanged, still False (saguaro.py:8941); no "experimental" label anywhere.
- Byte-identical paths with the feature OFF: the whole diff is display strings, comments, docstrings and docs. The
  NVIDIA hy4 fit branches (serve/model_pull.py:204-211) are untouched; no lock, thread or stdout code is
  introduced or touched anywhere in the diff, so nesting/interleaving checks are n/a. NO_ENGINE changed only in
  its comment (saguaro.py:790-792); the dict still has no hip entry, which is what DIVERGENCE.md:666-668 now
  claims, and its new line ref `saguaro.py:789` is exactly `NO_ENGINE = {`.
- Generated-file hygiene: serve/qfn_engine.py, engines/qfn/ and tools/saguaro/ appear nowhere in the diff
  (`git diff --name-only` empty), so nothing needed the extractor - matches the report.
- Tests really exercise the change: serve/test_new_engines_ui.py:353-354 asserts the new measured line AND the
  absence of "has not run"; tools/test_setup_hy4.py:243-247 pins the reworded hy4_about's survivors ("four
  cards", 32/590, clocks locked). All four plan-named modules run one at a time at HEAD: serve.test_new_engines_ui
  39 OK, tools.test_docs_new_engines 7 OK, tools.test_setup_amd 35 OK, tools.test_setup_hy4 35 OK - the report's
  numbers reproduce. tools/test_setup_amd.py's edits are comments only (:74-75, :104), logic untouched.
- No remaining stale Hy4-on-AMD "not run" claims outside history: docs/HY4-FLASH.md:173-178 and the CHANGELOG
  1.2.5 draft (CHANGELOG.md:142-144) already carry the same 445/17.3 facts; CHANGELOG.md:372 is a v1.1.x release
  entry (history, right to leave). The README table (README.md:45-46) now matches the AMD_SAGUARO table per the
  note at docs/AMD_SAGUARO.md:5.
- No secrets, no paths outside the repo, nothing but the plan-named modules run.

## Nits (none blocking)

1. docs/SPEEDS.md:15 footnote says "Reading: an 8K-token prompt", but the new cell at :11 quotes 445 tok/s from
   20K/78K-token reads; docs/BENCHMARKS.md:28 spells the sizes out, SPEEDS.md does not. The plan demanded exactly
   this cell, so this is a wording call, not a defect - the report's open Q3.
2. docs/BENCHMARKS.md:19's fourth column is "Prefill (2K / 8K prompt)"; the new :28 row's 445 is a 20K/78K read -
   honest inside the cell, mismatched against the header.
3. The new AMD half of hy4_about (saguaro.py:8998-8999) is asserted by no test; tools/test_setup_hy4.py:243-247
   only proves the T4 numbers survived the reword. The plan asks no pin, and the setup row is display-only.
4. serve/model_pull.py:200-202 and saguaro.py:8998 name the RX 9070 XT as the measurement PC on every AMD user's
   screen - a plain fact, but "measured on our RX 9070 XT" would read less like a claim about their card; both
   strings hold it in one place. The report's open Q5.
5. Commit numbering jumps 7 -> 9 (step 8 was the test runs, no change to commit); the REPORT matches.
