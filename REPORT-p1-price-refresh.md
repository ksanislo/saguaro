# REPORT P1 (1.2.6) - tools/refresh_prices.py as a one-step release action

## What changed, per plan step

**1. One source for the prices (serve/savings.py, commit f0f496e3a).**
Chose the plan's second option - REFERENCES is loaded from the checked-in file - over rewriting the
REFERENCES block in serve/savings.py from refresh_prices.py. Why: it is the smaller, clearer change.
The alternative would make the release tool text-rewrite Python source (regenerating six dict literals
with their raw-string regexes and their comment, plus another `--out` interaction for scratch runs), and
would keep two checked-in copies whose agreement was only ever enforced by test_openrouter_ids. Instead:

- `serve/savings.py`: the REFERENCES literal (six entries) and `PRICES_AS_OF = "2026-11"` are gone. A new
  `builtin_table()` reads `data/api-prices.json` (through the existing `parse_price_file`) at import and
  fills `REFERENCES`/`PRICES_AS_OF`; placeholder names are defined before the helpers because
  `file_prices -> check_price -> reference` runs during that import. A shipped file that is missing,
  unreadable or does not check out logs one line and leaves the table empty (Saved counts tokens only)
  - previously the code literal was a fallback copy; the plan's one-source option drops that second copy,
  and a non-checking shipped file is a release bug the serve tests now watch.
- `tools/refresh_prices.py` needed **nothing** for step 1: it already rewrote the file, and the built-ins
  are that file - one fetch, one file touched, the built-ins follow. `docs/RELEASE-CHECKS.md`'s row stays
  accurate untouched.

**2. The savings tests read their expected prices from the one source (commit 5c1a0c10c).**
serve/test_savings.py stops re-telling the November 2026 figures:

- new fixture `serve/testdata/api-prices-fixture.json` (fixed: refresh never rewrites it): the Counting
  and Page ledgers now get `prices=SV.PriceBook(tmp, FIXTURE)` instead of silently reading the live
  `data/api-prices.json`, so their arithmetic (0.1*0.15 + ..., hy4 0.6*0.035 + ..., ds 0.75...) stays true
  forever.
- `test_references`: no figures at all - which family a name resolves to, every quant, regex negatives,
  the flat APIs carrying no peak factor and DeepSeek's carrying 2.0 (a refresh keeps match/api/peak/ids
  as written).
- `test_cost`: expectation computed from the entry's own fields (lookup from the one source), the
  arithmetic is what is tested.
- `test_openrouter_ids`: reworded to guard what refresh must not change - shipped file checks out, ids
  unique and the fixed set of six, and `SV.REFERENCES == the file's entries` (the new one-source
  invariant).
- `PriceFiles`: the two built-in-figure expectations (0.15) became `SV.reference(...)` lookups.

Proof it works: with the step-2 code in place, `data/api-prices.json` was temporarily edited to a
2026-12-style refresh (GLM 0.0356/0.0035/0.0815, qwen in 0.22, inkling out 0.45, as_of 2026-12) and
`serve.test_savings` ran **36 tests OK with no test file touched**; the file was restored immediately
(`git checkout -- data/api-prices.json`; `git status` clean of it since). A scratch-tree simulation copy
was tried first and abandoned (serve.server's import chain); editing-and-restoring the real file was the
faithful and cheap way.

**3. The sanity guard in tools/refresh_prices.py (commit 1ec42d4df).**
`refresh()` now checks every family the list actually reprices before anything is written:

- output below input on the fetched pair -> refused, `--force` does not lift it;
- any of input/cached/output moving by more than `MAX_MOVE = 5.0`x (or to/from zero) -> refused,
  naming each figure and ratio ("glm-5.3-flash output 0.5 -> 0.0815 (x6.1): moved more than 5x"),
  shipped with `--force` (new flag);
- refusal = raise -> `main()` prints `refresh_prices: the fetch is refused: ...` to stderr, exit 1,
  the file and even its `.tmp` are never touched; `--check` shows the refusal too (exit 1).
The 2026-12 case from the plan (GLM-5.3-Flash 0.0356 in / 0.0815 out) trips the move guard
(cached x8.6, output x6.1) even though its output is above input - that's a test.

## Files
- serve/savings.py (step 1)
- serve/test_savings.py, serve/testdata/api-prices-fixture.json (new) (step 2)
- tools/refresh_prices.py, tools/test_refresh_prices.py (new) (step 3)
- this report

## Tests run (CPU only; no GPU anything - no engine, no CUDA/HIP binary, no nvidia-smi)
- `python -m unittest serve.test_savings`: OK, 36 tests - baseline before changes, after step 1, after
  step 2 (twice, incl. the refreshed-figures run above), and after step 3.
- `python -m unittest tools.test_refresh_prices`: OK, 7 tests (both guards, force-or-not below-input,
  exactly-5x ships, the 2026-12 GLM entry refused, refusal writes not a byte incl. no .tmp, --force
  ships through the CLI, --check on a clean list).
- `tools/refresh_prices.py --in serve/testdata/openrouter-models-sample.json --check`: rc 0, prints only
  "as_of: 2026-11 -> 2026-12" (sample figures match the shipped ones; guard silent; nothing written).
- Left to the manager / CI per the plan's limits: `serve.test_server` (imports savings.Ledger/zero but
  asserts names, not figures), the full `unittest discover -s serve` / `-s tools` runs, the doc tests
  (SETTINGS/RELEASE-CHECKS wording was left as-is and still describes the tool correctly), and every GPU
  suite - none of the changed code has a GPU surface at all.

## Open questions
- Did the plan mean `--force` to lift output-below-input too? The sentence attaches it to the 5x move
  only, so below-input stays an absolute refusal (with --force it still names the entry). One line in
  `refresh()` to change if a real API ever ships output under input.
- Step 1 removed the code-copy fallback: a corrupt `data/api-prices.json` at import now leaves
  built-ins empty (one log line; tokens-only Saved) instead of falling back to a second copy. That is
  the point of one source, but it is a behavior change worth the manager's blessing.
- `serve/testdata/api-prices-fixture.json` is the November 2026 figures frozen. Refreshes are expected
  to leave it alone (that's what makes the arithmetic durable); if a release ever wants the fixture to
  track the live table, that is a deliberate, separate decision (and it would re-break step 2).
- `PRICES_AS_OF` is "" when the file cannot be read (the Savings line then says "built-in prices," with
  an empty as_of); no test asserts that path.
- Unrelated pre-existing oddity, untouched: serve/test_savings.py's RenamedConfigs class sits below the
  file's mid-file `if __name__ == "__main__"` (found by the discover path only - same as before).
