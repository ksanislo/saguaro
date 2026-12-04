# REVIEW-RESULT - P1: valid API price defaults for every model Saguaro offers

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 5b832cbf285df5f6b3c337d65fa974b659949ac7..HEAD` (4 commits: 79b1d2746 the cherry-pick,
7f2922efa step 1, 6f079f758 step 3, ce761d402 the report; 4 files: data/api-prices.json, serve/test_savings.py,
docs/USING.md, REPORT-p1-pricing-defaults.md) against PLAN-p1-pricing-defaults.md and
REPORT-p1-pricing-defaults.md. Read-only review: no code edited, nothing committed but this file.

No correctness bugs found. The diff is data + tests + docs: every figure in data/api-prices.json was traced to the
source the report cites and checked against the evidence in scratch/ (the run's own fetches), the resolution test
really exercises the change, and the two plan-named test modules pass at the report's counts. Two trivial nits and
several observations for the manager follow; none blocks the merge.

## Findings

### Nits (trivial, non-blocking)

1. REPORT-p1-pricing-defaults.md:50 - "the 1-space JSON layout is byte-identical to json.dumps(indent=1)
   (verified)": the file is byte-identical to `json.dumps(doc, indent=1)` **plus a trailing newline** (checked:
   data/api-prices.json == dumps(indent=1)+"\n", and the file ends with a newline). The file itself is exactly what
   the tool's own writer produces (tools/refresh_prices.py:90 writes `json.dumps(out, indent=1) + "\n"`), so the
   layout claim holds for the file; only the wording drops the "+newline".
2. docs/USING.md:13 - the provider-list edit leaves a short trailing line ("in `token-savings.json`. The") where the
   paragraph rewrapped; the sentence reads fine, purely cosmetic.

### Observations (for the manager; no action required to merge)

- **as_of value** (data/api-prices.json:2, 2026-11 -> 2026-12): the plan's "keep its 1-space JSON layout and
  'as_of'" was read as keep the field and its format; the value moved to the fetch month, which is what the refresh
  tool stamps itself (tools/refresh_prices.py:86-89). The report flags this reading and offers the one-line revert
  (REPORT open question 1). The reading is the reasonable one - keeping a stale month under December figures would
  misstate the file - and the layout is preserved (nit 1 above is wording only).
- **The step-4 live refresh was not re-run in this review** (the review ran only the plan's two test modules, one at
  a time). The refusal claim was verified offline and holds: the quoted message matches the code's exact format
  (tools/refresh_prices.py:79-85 built, :109 printed); the ratio is right - input 0.15 -> 0.02 is x7.5 (> 5), while
  cached x3.0 and output x3.0 are under the guard, so input alone is listed; and "nothing written on refusal" is
  structural (the write at tools/refresh_prices.py:118-121 happens only after refresh() returns) and pinned by
  tools/test_refresh_prices.py:79-97 (byte-for-byte file, no temp file, rc != 0). The scratch OpenRouter list
  (scratch/openrouter-models.json, the tool's own 01:20 PST fetch) holds DeepSeek at 0.02/0.001/0.20 and every other
  figure the table ships, so the refusal is what a re-run would say unless OpenRouter's list moved since.
- **REPORT open questions 2/3 are real and honestly flagged**: a later move back to Artificial Analysis's Inkling
  figures (x2.5) or to the old Hy4 figures (x2) would pass under the 5x guard and ship silently. The guard only
  catches >5x (tools/refresh_prices.py:37,71-73). Worth a human look at thinkingmachines.ai's and Tencent's
  pricing pages when reachable; the report says the same.
- **Single-source entries**: ERNIE (0.28/0.028/1.13) ships on Artificial Analysis alone - OpenRouter lists only
  `baidu/ernie-5.5-flash-preview:free` at $0/$0 with no cache price (verified in scratch/openrouter-models.json;
  parse_openrouter would skip it for the missing cache price, serve/savings.py:218-222, and the canonical id does not
  match the ":free" id anyway, so a future paid listing takes over - the report's precedent claim holds); Ling
  (0.5/0.05/1.0) ships on OpenRouter alone with AA pricing it null (verified: the AA row after slug ling-3-2-air
  carries null input/output). Each is the best source the plan's order leaves, caveated as REPORT open questions
  5/6.
- **MiniMax's off-peak window is not modeled** (REPORT open question 4): verified - OpenRouter's overrides block for
  minimax/minimax-m3.1-flash prices 15:00-01:00 UTC at exactly the old shipped figures (0.075/0.0075/0.3), and the
  new ones are the base. Modeling it needs a per-API peak window in serve/savings.py (deepseek_peak at :414-417 is
  DeepSeek's hours); out of this plan's scope as the report says, but the Saved line overstates those hours 2x until
  someone models it.
- **CYBER-FROST-3.8-PS unpriced on purpose** (REPORT open question 7): verified no source lists it - the OpenRouter
  list's only "cyber" hit is a `cyber_index` benchmark field, not a model - and the test pins it unpriced
  (serve/test_savings.py:152-157), so widening the qwen regex is a deliberate future change. Consistent with the
  plan's "never invent a price".
- **Qwen4-35B-A3B regions** (REPORT open question 8): the Alibaba page (scratch/page-alibaba2.txt) carries Beijing
  $0.06/$0.36 (0<Token<=1M) and four regions at $0.057/$0.339 with "Context cache enjoys a discount" and "Batch
  calls at half price"; the cherry-pick's Beijing figures stand and AA backs them (0.06/0.36, cache 0.003 at 95%
  off - verified in the AA row after slug qwen4-35b-a3b in scratch/page-aa-ling.txt).

## The brief's checklist, item by item

- **Correctness bugs**: none found. Details under "What was verified" below.
- **Behaviour with the feature OFF unchanged (byte-identical paths)**: there is no feature toggle in this diff - no
  code path is gated. serve/savings.py, serve/server.py, saguaro.py and every engine file are untouched; the only
  runtime-visible change is the data file's contents, which is the plan's point (the Saved line right out of the
  box). Live prices stay off by default (serve/savings.py:275-279 untouched), so a default install still dials
  nothing. The new test's PriceBook is built live=False with no folder (serve/test_savings.py:130), so it starts no
  fetch thread and touches no cache (serve/savings.py:332-336 returns before the lock).
- **Locks / threads / stdout interleaving**: nothing added. No lock is acquired in the diff; the new test creates
  no thread (above) and prints nothing; no code file changed, so no print path moved.
- **Generated file**: serve/qfn_engine.py is not in the diff (the 4 changed files are the ones listed above) - the
  generator/source rule is not engaged.
- **Tests that really exercise the change**: yes. The new OfferedFamilies test (serve/test_savings.py:103-157) reads
  the setup's own constants and tools/qfn/download.json, so a rename fails it until the price file follows, and it
  checks every served name through PriceBook.reference - the path the Saved line actually takes
  (Ledger.price at serve/savings.py:514-516 calls book.reference) - resolving to exactly its own entry and no
  other's. Ran it (below): green. The id-set pin gained the three new ids (serve/test_savings.py:79-80) and the
  sample-mapping test's end-to-end id check was rebuilt around what the sample actually lists
  (serve/test_savings.py:458-462) - the sample holds 6 ids and the 3 new entries are not among them, so the new
  assertions are right (verified the sample's id set and that parse_openrouter skips unlisted families,
  serve/savings.py:213-225).
- **No paths outside the repo, no secrets**: the diff adds no absolute paths, no URLs beyond the public OpenRouter
  list the tools already use, no keys or tokens. The test reads only in-repo paths (ROOT / data, ROOT /
  tools/qfn/download.json, saguaro.py constants). The report cites scratch/ fetches, which are git-ignored and
  inside the worktree.

## What was verified, and how

1. **The cherry-pick is the plan's, not redone**: `git diff 79b1d2746^ 79b1d2746 | git patch-id` and the same for
   7039ece67 give the identical patch-id (0c1d1b9e...), so 79b1d2746 == 7039ece67 content-wise, as the report
   claims (REPORT:146-147).
2. **Every figure against its cited source** (the report's core promise - "each figure traceable to a source"):
   - DeepSeek 0.15/0.003/0.6 peak 2.0: scratch/page-deepseek.txt carries "1M INPUT TOKENS (CACHE MISS) OFF-PEAK
     $0.15 ... PEAK $0.3", "CACHE HIT) OFF-PEAK $0.003 ... PEAK $0.006", "1M OUTPUT TOKENS OFF-PEAK $0.6 ... PEAK
     $1.2", and "Off-peak rates are half of the peak rates. Peak hours are 01:00 - 04:00 and 06:00 - 10:00 UTC,
     Monday through Friday" - which is also exactly what serve/savings.py:414-417's deepseek_peak encodes. OpenRouter's
     $0.02/$0.001/$0.20 (scratch/openrouter-models.json) matches neither band: the report's "promotion, not list
     price" call and the do-not---force advice are sound.
   - MiniMax 0.15/0.015/0.6: scratch/page-minimax2.txt carries "M3.1-Flash 1.00 4.00 0.10" yuan per 1M (input /
     output / cache read); OpenRouter's base is exactly 0.15/0.015/0.6 (~6.67 CNY/USD) and its overrides block prices
     15:00-01:00 UTC at exactly the old shipped 0.075/0.0075/0.3 - the report's "the old figures were the override
     window" claim checks out to the digit.
   - Hy4 0.07/0.003/0.281 and Inkling 0.06/0.012/0.24: exactly OpenRouter's current per-token strings
     (scratch/openrouter-models.json); the old Hy4 figures are exactly half the current list, as the report says.
     AA's Inkling row (scratch/page-aa-mini.txt): "$0.15 per 1M input tokens ... $0.50 per 1M output tokens (based
     on Thinking Machines's API)" - the three-way disagreement is real and reported as such.
   - GLM 0.15/0.03/0.5 and Qwen3.8 0.15/0.016/0.47: OpenRouter agrees (unchanged entries); no separate
     qwen3.8-flash-next listing exists on the list, so the qfn family's mapping to the qwen3.8-flash entry is the
     only one available and the report's "the list agrees" is accurate.
   - Ling 0.5/0.05/1.0: OpenRouter's inclusionai/ling-3.2-air strings (0.0000005/0.000001/0.00000005 per token)
     convert to exactly those; AA prices Ling-3.2-air null (checked the AA row).
   - ERNIE 0.28/0.028/1.13: the AA row after slug ernie-5-5-flash in scratch/page-aa-ling.txt carries
     price1mInputTokens 0.28, price1mOutputTokens 1.13, cacheHitPrice 0.028, cacheHitDiscountPercent 0.9.
   - Qwen4 0.06/0.003/0.36: the AA row after slug qwen4-35b-a3b carries 0.06/0.36/0.003 at 95% off; the Alibaba
     page backs 0.06/0.36 (regions and cache wording as quoted above).
   - CYBER-FROST-3.8-PS: not on OpenRouter's list (the only "cyber" hit is a benchmark field), so "no source lists
     it" holds.
3. **The regexes fit exactly their own families** (the plan's step-1 question): walked every match regex against
   every served name by hand and confirmed by the test - `ling[-_.]?3\.2[-_.]?air` does not fit "inkling-2-mini"
   (no 3.2) nor the list's lingsante variants; `qwen[-_.]?3\.?8[-_.]?flash` does not fit "qwen4-35b-a3b" (needs
   3.8) and the qwen4 regex does not fit the Qwen3.8 quants; `CYBER-FROST-3.8-PS` fits no entry at all; the deepseek
   entry's `deepseek[-_.]flash` alternative is pre-existing (untouched in this diff). The negative cases stay pinned
   at serve/test_savings.py:64-65.
4. **The offered-family set is complete**: saguaro.py's FAMILIES (:838) is the 8 the test names, and the config
   writers are exactly those the test covers - glm :4480 (MODEL_NAME), deepseek :7462 (DS4_MODEL_NAME /
   DS4_ABL_MODEL_NAME), ernie :7810 (ERNIE_MODEL_NAME, whatever the quant), minimax :8347 (MM3_MODEL_NAME), qfn
   :9215 and the metal variant :9611 (the download.json quant names - including CYBER-FROST's, pinned unpriced),
   hy4 :9956, ik2 :10504, ling :10917 (LING_MODEL_NAME). Qwen4-35B-A3B is not a saguaro.py config but the manager's
   note says to price it, and the test covers it (:145-150). The report's "any other: none found" holds.
5. **The JSON layout**: data/api-prices.json is byte-identical to json.dumps(indent=1)+"\n" (checked programmatically),
   i.e. exactly what tools/refresh_prices.py:90 would write; it parses through serve/savings.py's own loader (the
   tests run it: load_price_file at serve/test_savings.py:129 returns non-None and every entry checks out via
   check_price, serve/savings.py:72-95).
6. **The tests, run one at a time with /opt/llm/saguaro/.venv/bin/python (3.13.5), CPU only**:
   - `python -m unittest discover -s serve -p "test_savings*"` (the plan's `cd serve && ... discover -p
     "test_savings*"`, run from the root since this review may not cd): **37 tests, OK** in 0.8s - the report's count.
     (The ResourceWarnings from serve/telemetry.py are pre-existing and unrelated to this diff.)
   - `python -m unittest tools.test_refresh_prices`: **7 tests, OK** - the report's count; its fixture is inline and
     independent of the shipped file, so the figure changes cannot move it (as the report says, REPORT:54-56,127).
   - The plan's step-4 live run (tools/refresh_prices.py --out ...) was not re-run here - the review ran only the
     plan's test modules - and its refusal was verified offline instead (observation 2 above).
7. **No GPU anywhere in this review**: no CUDA/HIP binary, no engine build or run, no nvidia-smi; both test modules
   are CPU-only (urllib mocked throughout, serve/test_savings.py:6).

## GPU tests left to the manager

None - this plan touches no GPU code (the report's GPU section is accurate: no CUDA/HIP test binaries, no engine,
no nvidia-smi). The release line's GPU rows (docs/RELEASE-CHECKS.md) are untouched.