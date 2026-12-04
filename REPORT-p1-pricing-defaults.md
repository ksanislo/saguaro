# REPORT - P1: valid API price defaults for every model Saguaro offers (data/api-prices.json)

Branch `saguaro/q1-p1-pricing-defaults`, base `dev` (5b832cbf2). Done 2026-12-04. CPU/data only: no GPU code
built or run, no CUDA/HIP binary, no engine, no nvidia-smi. Every figure below was read from a source fetched
2026-12-04 (timestamps in PST are the scratch files' mtimes); no price was invented, and the ones a source does
not carry are said to be missing.

## The table - every family the setup offers

`input / cached / output` are $ per 1M tokens. "OR list" = OpenRouter's public model list
(https://openrouter.ai/api/v1/models, fetched 2026-12-04 01:20 PST, scratch/openrouter-models.json, 468 models;
re-fetched live by the step-4 refresh_prices run, which found the list unchanged). "AA" = Artificial Analysis
(artificialanalysis.ai, pages fetched 01:36 PST, scratch/page-aa*.txt). Dates are fetch dates.

| family | entry | input | cached | output | source URL(s) | note |
|---|---|---|---|---|---|---|
| GLM-5.3-Flash | glm-5.3-flash | 0.15 | 0.03 | 0.5 | OR list 2026-12-04 (z-ai/glm-5.3-flash) | unchanged - the list agrees with the shipped figures. Z.ai's own pricing page was not fetched (no disagreement signal to chase). |
| DeepSeek-V4.1-Flash (and its -abliterated quant) | deepseek-v4.1-flash | 0.15 | 0.003 | 0.6, peak 2.0 | DeepSeek API Docs "Models & Pricing" (api.deepseek.com docs; the page names BASE URL https://api.deepseek.com), fetched 01:33 PST, scratch/page-deepseek.txt; OR list 2026-12-04 | unchanged - **the plan's known open item, decided with evidence**: DeepSeek's own page lists 1M input (cache miss) $0.15 off-peak / $0.30 peak, cache hit $0.003 / $0.006, output $0.60 / $1.20, and "off-peak rates are half of the peak rates" (peak Mon-Fri 01:00-04:00, 06:00-10:00 UTC) - so the entry's 0.15/0.003/0.6 + peak 2.0 IS the first-party list price. OpenRouter's $0.02/$0.001/$0.20 matches neither off-peak nor peak (a promotion or variant, not the list) - the step-4 refresh refused it at x7.5 and that refusal is correct; do not --force. The entry's `deepseek[-_.]flash` alternative covers DeepSeek's own footnote: "deepseek-flash" is the current model name and the legacy deepseek-v4-flash names are served by V4.1-Flash-1017 at the Flash price. |
| MiniMax-M3.1-Flash | minimax-m3.1-flash | 0.075 -> **0.15** | 0.0075 -> **0.015** | 0.3 -> **0.6** | MiniMax's own pricing page https://platform.minimax.cn/docs/pricing/overview (og:url recorded in the page), fetched 01:34 PST, scratch/page-minimax2.txt: MiniMax-M3.1-Flash 1.00 / 0.10 / 4.00 yuan per 1M (input / cache read / output); OR list 2026-12-04 | changed. The first-party list (one price, no time split) and OpenRouter's base agree: 1.00 yuan -> $0.15 implies ~6.67 CNY/USD, and OR's base is exactly 0.15/0.015/0.6. The shipped November figures were exactly half - they are OpenRouter's 15:00-01:00 UTC override window (the entry's `overrides` block prices that window at 0.075/0.0075/0.3), a time-of-day discount, not the list price. The window is not modeled: the schema's peak factor is DeepSeek's own hours and the plan asks for DeepSeek's peak factor only (open question 4). |
| Hy4-Flash | hy4-flash | 0.035 -> **0.07** | 0.0015 -> **0.003** | 0.1405 -> **0.281** | OR list 2026-12-04 (tencent/hy4-flash) | changed. Tencent's first-party page could not be used: the fetch came down as corrupt binary (compressed bytes decoded as UTF-8 with replacement characters - unrecoverable, scratch/page-tencent.txt). AA lists no Hy4-Flash (its table prices the larger "Tencent Hy4" at 0.834/2.501, cache 0.042 - a different model). OpenRouter is source #1 and nothing readable contradicts it, so its current figures ship. The old figures were exactly half the current list (likely a November promotion on OR's side); if Tencent's own list says otherwise, revisit - note a later move back down would be x2, under the 5x guard, and would ship silently (open question 3). |
| Qwen3.8-Flash(-Next), every quant (UD-Q4_K_XL, Q8_0, GSQ-RCO-IQ3_S, GSQ-RCO-IQ1_M) | qwen3.8-flash | 0.15 | 0.016 | 0.47 | OR list 2026-12-04 (qwen/qwen3.8-flash) | unchanged - the list agrees. Qwen's own pricing page was not fetched (no disagreement signal). |
| Inkling 2 Mini | inkling-2-mini | 0.075 -> **0.06** | 0.015 -> **0.012** | 0.3 -> **0.24** | OR list 2026-12-04 (thinkingmachines/inkling-2-mini); AA "Inkling 2 Mini - Intelligence, Performance & Price Analysis" 2026-12-04, scratch/page-aa-mini.txt: "$0.15 per 1M input tokens ... $0.50 per 1M output tokens ... based on Thinking Machines's API", cache discount 90%; Thinking Machines' own pages (news scratch/page-tm.txt, models scratch/page-tm2.txt, 01:34-01:35 PST) publish no prices at all | changed, and the sources disagree three ways: OR 0.06/0.012/0.24 vs AA 0.15/0.50/0.015 vs the shipped November figures 0.075/0.015/0.30. The first-party (Thinking Machines) lists no price on the pages fetched, so the plan's tie-break ("pick the first-party list price") has nothing to pick and the source order decides: OpenRouter (#1) ships (open question 2 - AA's input figure is 2.5x OR's and a later move
back to AA's figures would pass under the 5x guard, shipping silently). |
| Qwen4-35B-A3B (the agent model paul/mortar run; not in saguaro.py FAMILIES) | qwen4-35b-a3b | 0.06 | 0.003 | 0.36 | Alibaba Cloud Model Studio "Model Prices" (the page carries nodeId 2987148; the fetcher recorded no URL), fetched 01:36 PST, scratch/page-alibaba2.txt: qwen4-35b-a3b, China (Beijing) $0.06 in / $0.36 out per 1M (0<Token<=1M), "Context cache enjoys a discount"; other regions (HK, Frankfurt, Virginia, Tokyo) $0.057/$0.339, "Batch calls at half price"; AA 2026-12-04 (comparison table on the Ling page, scratch/page-aa-ling.txt): "Qwen4 35B A3B" 0.06/0.36, cache 0.003 (95% off) | unchanged from the cherry-pick (79b1d2746) - both sources back it. Not in OpenRouter's list (only qwen4-max is), so the live fetch keeps the shipped figures - test_openrouter_ids and the sample-mapping test pin that. Alibaba's page gives no cache number ("enjoys a discount"); AA's 95%-off figure (0.06 x 0.05 = 0.003) matches the cherry-pick's. Beijing/first-listed region kept over the $0.057/$0.339 regions (open question 8). |
| Ling (ling-3.2-air) | **ling-3.2-air (new)** | 0.5 | 0.05 | 1.0 | OR list 2026-12-04 (inclusionai/ling-3.2-air: prompt 0.0000005, completion 0.000001, input_cache_read 0.00000005) | added. AA prices Ling-3.2-air null (no price); inclusionai.com/pricing exists (the URL is referenced inside the fetched consent wall) but its content was not fetched (scratch/page-inclusion.txt is 8 KB of GDPR scripts); the Baidu Qianfan page fetched (scratch/page-baidu.txt) carries no pricing content. OpenRouter (#1) is the only source with figures, so they ship. The new match `ling[-_.]?3\.2[-_.]?air` fits "ling-3.2-air" and quant suffixes, and fits no other family's ids - not "inkling-2-mini" (the `3\.2` after the separator fails) and not OpenRouter's "lingsante-3.1-air-vl" (a different model); the resolution test checks this. |
| ERNIE (ernie-5.5-flash-preview) | **ernie-5.5-flash-preview (new)** | 0.28 | 0.028 | 1.13 | AA 2026-12-04, comparison table on the Ling page (scratch/page-aa-ling.txt): "ERNIE 5.5 Flash Preview" (slug ernie-5-5-flash) 0.28 in / 1.13 out, cache 0.028 (90% off) | added. OpenRouter lists only "baidu/ernie-5.5-flash-preview:free" at $0/$0 with no cache price - a free tier is not a list price (and parse_openrouter would skip the entry anyway: no cache price to read). Baidu's fetched page is the Qianfan docs center with no pricing content. AA (#3) is the only real price list for the model, so it ships, with that caveat (open question 5). The "openrouter" id is pinned to the canonical "baidu/ernie-5.5-flash-preview" (not in OR's list today), so a future OR listing of the paid variant takes over on the live fetch - the qwen4-35b-a3b precedent; the shipped figures count until then. |
| CYBER-FROST-3.8-PS (the qfn family's third-party fine-tune quant) | - none, on purpose | - | - | - | no source lists an API price for it | left out, as the plan says for a model no source prices: Blackfrost-AI's fine-tune of Qwen3.8-Flash-Next served under its own name (saguaro.py's cyber-frost config writes model_name "CYBER-FROST-3.8-PS"); it is a quant of the priced Qwen3.8-Flash-Next family, not a family of its own, and inventing a price for it is exactly what the plan forbids. Its runs' Saved line counts tokens only. The OfferedFamilies test pins it unpriced, so widening the qwen regex to fit it is a deliberate test change (open question 7). |

No offered family is left without an entry except CYBER-FROST-3.8-PS above (a quant, not a family). The setup's
families are saguaro.py's FAMILIES - glm, deepseek, minimax, qfn, hy4, ling, ik2, ernie - plus Qwen4-35B-A3B,
which the manager's note says to price (an agent model, not in FAMILIES); "any other": none found (the config
writers in saguaro.py are exactly these, and tools/maya_quants.py's list is a subset).

## What changed vs the shipped file

vs the plan's base (5b832cbf2, the file before the cherry-pick):

- cherry-pick 79b1d2746 (= 7039ece67, saguaro/fix-1211; diff verified identical, not redone): + qwen4-35b-a3b
  entry; the id-set and sample-mapping test changes.
- step 1, commit 7f2922efa: serve/test_savings.py + the OfferedFamilies resolution test (below) + `import re`.
- step 2: research only - no tracked file changed, so nothing to commit; the evidence is the table above and
  scratch/ (git-ignored).
- step 3, commit 6f079f758: data/api-prices.json - as_of 2026-11 -> 2026-12; MiniMax 0.075/0.0075/0.3 ->
  0.15/0.015/0.6; Hy4-Flash 0.035/0.0015/0.1405 -> 0.07/0.003/0.281; Inkling 0.075/0.015/0.3 -> 0.06/0.012/0.24;
  + ling-3.2-air (Inclusion AI, 0.5/0.05/1.0) and ernie-5.5-flash-preview (Baidu, 0.28/0.028/1.13). Unchanged:
  DeepSeek (0.15/0.003/0.6, peak 2.0), GLM (0.15/0.03/0.5), Qwen3.8 (0.15/0.016/0.47), Qwen4 (0.06/0.003/0.36),
  and every existing entry's match regex and openrouter id. Tests: the id-set pin gains the two new ids; the
  resolution test's ling/ernie expectations flip from "none yet" to their entries. docs/USING.md's Saved-line
  provider list gains "Inclusion AI's or Baidu's" (the plan's "if a provider is added" - two were added). The
  1-space JSON layout is byte-identical to json.dumps(indent=1) (verified), and the file still parses through
  serve/savings.py's own loader (the tests run it).
- step 4: runs only - the refresh was refused and wrote nothing (below), so nothing to commit; the output is here.
- deliberately untouched: serve/testdata/openrouter-models-sample.json and serve/testdata/api-prices-fixture.json
  keep their November figures - they are fixed by design ("fixed figures: refresh never touches this file"; the
  tests check the mapping mechanics against them, never the current numbers), and tools/test_refresh_prices.py
  carries its own inline fixture. No docs other than USING.md pin price figures (checked by grep).

The new test (step 1, serve/test_savings.py OfferedFamilies): reads saguaro.py's FAMILIES and the model-name
constants (MODEL_NAME, DS4_MODEL_NAME, DS4_ABL_MODEL_NAME, MM3_MODEL_NAME, HY4_MODEL_NAME, LING_MODEL_NAME,
IK2_MODEL_NAME, ERNIE_MODEL_NAME) and tools/qfn/download.json's quant names, so a rename in the setup fails the
test until the price file follows; checks every served name through PriceBook.reference (the Saved line's path)
resolves to exactly one entry - its own, verified by openrouter id - and that no other entry's match regex fits
it (the cross-family collision check). Qwen4-35B-A3B is covered although it is not in FAMILIES; CYBER-FROST-3.8-PS
is pinned unpriced. At the step-1 commit ling/ernie were pinned unpriced ("no entry yet"); step 3 flipped them.

## Tests run and their results (CPU only; /opt/llm/saguaro/.venv/bin/python, 3.13.5)

Run one at a time, only the modules the plan names:

1. `python -m unittest serve.test_savings.OfferedFamilies -v` (step-1 verification): 1 test, OK.
2. `cd serve && python -m unittest discover -p "test_savings*"` - run twice, after the step-3 edits and again as
   the formal step-4 run: **37 tests, OK** both times (36 before step 1 added OfferedFamilies).
3. `python -m unittest tools.test_refresh_prices -v` (step 4): **7 tests, OK** (unchanged by this plan - its
   fixture is inline and independent of the shipped file).
4. `python tools/refresh_prices.py --out scratch/api-prices-refresh.json` (step 4, live fetch - the plan's run):
   **refused, rc=1, nothing written** (scratch/api-prices-refresh.json does not exist), saying exactly:

       refresh_prices: the fetch is refused: deepseek-v4.1-flash input 0.15 -> 0.02 (x7.5): moved more than 5x
       - if the list really prices them so, --force ships it

   That is the guard doing its job, and it is the plan's known open item answered: DeepSeek's own pricing page
   (above) lists $0.15/$0.003/$0.60 off-peak with peak at double, so $0.02 is not the list price and the file
   keeps $0.15 - --force must NOT be used here. The refusal also confirms two things: the live list still holds
   DeepSeek at $0.02 (the scratch/ list of 01:20 PST is current), and every other entry we touched now matches
   the list - no other move was reported (MiniMax 0.15/0.015/0.6, Hy4 0.07/0.003/0.281, Inkling 0.06/0.012/0.24,
   Ling 0.5/0.05/1.0 all agree; ERNIE's canonical id and Qwen4's are not in the list, so their shipped figures
   stay, as the tool says for unlisted families).
5. Read-only check, not run (the plan names only the two modules above): serve/test_server.py's savings tests
   assert display names and structure, never price figures, so the figure changes cannot affect them.

## GPU tests left to the manager

None - this plan touches no GPU code: no CUDA/HIP test binaries, no engine build or run, no nvidia-smi. The
release line's GPU rows (docs/RELEASE-CHECKS.md) are unchanged and out of scope here.

## Open questions / decisions to confirm

1. **as_of**: "keep its 1-space JSON layout and 'as_of'" was read as keep the field and its format; the value
   moved 2026-11 -> 2026-12 because every changed figure comes from a 2026-12-04 fetch (and refresh_prices
   stamps the fetch month itself). If the intent was to keep the value, it is a one-line revert.
2. **Inkling 2 Mini**: three-way disagreement (OR 0.06/0.012/0.24; AA 0.15/0.50/0.015 "based on Thinking
   Machines's API"; Thinking Machines publishes nothing on the pages fetched). OpenRouter won on the plan's
   source order. If TM's real list is AA's, the file is 2.5x low - and a later refresh back to AA's figures
   would move x2.5, under the 5x guard, shipping silently. Worth a human look at thinkingmachines.ai's pricing
   page (not among the pages fetched).
3. **Hy4-Flash**: Tencent's first-party page is unreadable (corrupt fetch), so OpenRouter's current list ships;
   the old figures were exactly half of it. Same silent-move risk as Inkling if Tencent's list is the old one.
4. **MiniMax's off-peak window**: OpenRouter prices 15:00-01:00 UTC at half the list (its `overrides` block;
   the shipped November figures were exactly that). Not modeled - the plan asks for DeepSeek's peak factor only,
   and savings.py's peak logic is DeepSeek's hours. Consequence: during 15:00-01:00 UTC the Saved line counts
   the list price while the API would charge half (overstated 2x for those hours). Modeling it needs a
   per-API peak window in savings.py - out of this plan's scope.
5. **ERNIE** ships on AA's figures alone (0.28/0.028/1.13); OR lists only a $0 :free variant and Baidu's fetched
   page has no pricing. If Baidu Qianfan's own list (yuan) differs, revisit; the canonical openrouter id is
   pinned so a future OR listing of the paid variant takes over automatically.
6. **Ling** ships on OpenRouter's figures alone (0.5/0.05/1.0); inclusionai.com/pricing was not fetched (consent
   wall) and AA has no price. Same caveat.
7. **CYBER-FROST-3.8-PS** is deliberately unpriced (pinned in the test). If the manager wants it priced at its
   base model's API price (Qwen3.8-Flash-Next), that is a deliberate regex widening plus a test change - not
   done here, because no source lists a price for it and the plan says never invent one.
8. **Qwen4-35B-A3B regions**: Alibaba lists Beijing at $0.06/$0.36 and four other regions at $0.057/$0.339;
   the cherry-pick's Beijing/first-listed figures stand (AA backs them). The cache 0.003 is AA's 95%-off figure
   (Alibaba's page says "enjoys a discount" without a number).
9. **DeepSeek on OpenRouter** ($0.02/$0.001/$0.20) matches neither off-peak nor peak - a promotion or a variant
   on OR's side. The >5x guard refuses it and the file keeps the first-party list; do not --force. If OR later
   shows $0.15 again, the refusal disappears on its own.
10. The two testdata fixtures keep November figures on purpose (fixed by design); nothing to update there.

## Notes for the manager (tool trouble vs task trouble)

- **curl is denied by this session's permission rules** (`curl *` -> deny), so no page could be fetched by
  hand. Everything needed was already in the worktree: the previous (interrupted) run of this plan had fetched
  the sources into scratch/ the same morning (01:20-01:36 PST), and the repo's own tool (refresh_prices.py via
  urllib - allowed) fetched the live OpenRouter list successfully in step 4. No work was lost to this.
- **scratch/page-tencent.txt is corrupt**: the fetcher stored compressed bytes decoded as UTF-8 with replacement
  characters - unrecoverable, so Tencent's first-party page yielded nothing (tool trouble, not the model's).
- **scratch/page-inclusion.txt is a GDPR consent wall** (8 KB of scripts; the /pricing URL is visible inside it
  but the content was not fetched) and **scratch/page-baidu.txt is the Qianfan docs center with no pricing
  content** - both fetcher/target gaps, said in the table where they cost evidence.
- **The fetcher records no source URLs** in the page files, so this report cites site + page title + fetch date
  + scratch path for each, plus the og:url where the page carried one (MiniMax) and URLs visible in page
  content (inclusionai.com/pricing, api.deepseek.com's base, Alibaba's nodeId 2987148). No URL was guessed.
- **The system python3 lacks jinja2** (serve.frontend needs it); every run used /opt/llm/saguaro/.venv/bin/python
  (3.13.5), the interpreter the task allows.
- **The run was interrupted three times** (host moves) and resumed from git state each time; steps were
  committed as they completed, so nothing was redone. The cherry-pick step had already landed before the first
  interruption (79b1d2746, diff verified byte-identical to 7039ece67) - verified, not re-applied.
- Extracting AA's figures took several regex passes (the pages are Next.js flight payloads with the price rows
  as embedded JSON); the ERNIE / Qwen4 / Ling rows were found in the comparison table embedded in the Ling
  page. No test failed unexpectedly at any step; the only red-to-green staging was deliberate (ling/ernie
  pinned unpriced at step 1, flipped at step 3).
- Hygiene: everything written is inside the worktree (scratch/ for temp files, git-ignored); no path outside
  it was read, listed or written; no GPU command of any kind was run.

## Commits

- 79b1d2746 - step 0: the cherry-pick (pre-existing when this run resumed; verified, not redone).
- 7f2922efa - step 1: the resolution test (served names -> exactly one own entry; ling/ernie/CYBER-FROST staged).
- (step 2: research only - no tracked change, nothing to commit.)
- 6f079f758 - step 3: data/api-prices.json (figures, + ling + ernie, as_of 2026-12), the test pins, USING.md.
- (step 4: runs only - the refresh was refused and wrote nothing; output above.)
- this report - added with `git add -f` (REPORT-*.md sits in .git/info/exclude, the house way).