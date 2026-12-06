# REVIEW-RESULT — dx1-drafting-docs

**Verdict: MERGE-WITH-NITS** — no blocking finding. The diff `787351163..HEAD` is docs-only (11 doc pages +
CHANGELOG's unreleased section + the report), carries the 12-05 ruling plainly once (`docs/USING.md:45-50`),
corrects the drafting answer-identity claims the plan names, and the plan's completion bar (`tools/test_*doc*`
green) holds — all six modules re-run here, one at a time, CPU-only, at the report's exact counts. Three nits and
two observations below; none blocks the merge.

## What was checked

- **Diff shape**: `git diff 787351163..HEAD --name-only` — CHANGELOG.md, REPORT-dx1-drafting-docs.md and 11
  docs/*.md pages only. No code, no `serve/qfn_engine.py`, no `engines/`, no `saguaro.py` (the one non-drafting
  edit is a SETTINGS.md row, see below). Working tree clean; five commits (`00a45be7f`, `7f28c35a2`, `716f4e582`,
  `444cd6b1d`, `883c5a463`), each staging only its own files, no Co-Authored-By / Claude-Session / Assisted-by
  lines in any message.
- **Feature-OFF unchanged**: trivially — no code path is touched. `serve/qfn_engine.py` absent from the diff, so
  nothing hand-edited it and no re-extract is owed.
- **Locks / threads / stdout interleaving**: N/A — the diff adds no code.
- **The ruling's numbers and recipe**: `docs/USING.md:45-50` states propose/decide, near-identity, the 12-05
  measurements (1/200 native MTP, 4/200 DeepSeek MTP, all near-ties) and the recipe (drafting off +
  `SAGUARO_ELASTIC_SLOTS_GIVE=0`), matching the plan; the CHANGELOG bullet (`CHANGELOG.md:85-90`) sits at the end
  of the unreleased `### Saguaro 1.3.2` section; the SETTINGS.md rewrite (`docs/SETTINGS.md:525-535`) keeps the old
  48-token V100 measurement as history with the correction that longer runs did not hold it. The anchor
  `SETTINGS.md#repeatable-answers` resolves (heading at `docs/SETTINGS.md:494`); `--drafting off` is a real flag
  (`docs/SETTINGS.md:907`).
- **Code citations re-verified**: `src/ik2/metal/kernels/ik2.metal:245` ("a few tokens (a verify window) by the
  one-token kernel's own body ... the rows' sums are ik2_mv1_blocks' to the bit"), `:191` ("each token's sums those
  of a one-token product"), `:462` ("the same sums whatever T"); `src/metal/metal_model_test.cpp:427`
  (`require(got == ref, "window decoding differs from plain decoding")`); the give path's `evicted`/`refilled`
  counters at `engines/qfn/src/program/generate.cpp:14580`+ (counters at `:14591`); the
  `SAGUARO_UPDATE_REEXEC` row's mechanism at `saguaro.py:3629` (guard) and `:3637` (set to `1` before `os.execv`).
- **The pre-existing red test**: proven. `git show 787351163:docs/SETTINGS.md | grep -c SAGUARO_UPDATE_REEXEC` = 0;
  `git log -S SAGUARO_UPDATE_REEXEC -- docs/SETTINGS.md` shows only `444cd6b1d`; the setting arrived with
  `0910c2318`, an ancestor of the base (verified with `git merge-base --is-ancestor`). The new row
  (`docs/SETTINGS.md:247`) is accurate against the code and is the minimal fix the plan's "tests green" bar needs.
- **Tests re-run** (house venv, one module at a time, none starts an engine): `tools/test_api_doc.py` OK (4),
  `tools/test_docs_new_engines.py` OK (7, incl. `test_links_resolve`), `tools/test_docs_testing.py` OK (4),
  `tools/test_models_doc.py` OK (6), `tools/test_settings_doc.py` OK (5), `tools/test_tuning_doc.py` OK (3). The
  glob matches exactly these six. Counts match the report's table.
- **Paths / secrets**: the doc changes contain no absolute paths and no secrets; the REPORT's prose names the
  worktree and the venv interpreter only (house style — the same was accepted in prior review commits).
- **Grep sweep for the plan's terms** ("same answers", "exact", "does not change", "bit-identical" near
  drafting/MTP/DSpark/DFlash) re-run over README.md, CHANGELOG.md, docs/: every remaining hit is released history
  (CHANGELOG's released sections, `docs/release-notes-*.md`), a measurement record (`docs/EXL3_HIP_SCALAR_ROWS.md:29`
  "drafting was not timed", `docs/ds4-skip-unpicked.md:51`), a non-drafting claim (kernel/placement/scheduling rows
  the report lists), a proper-noun reference (`docs/FEATURES.md:686`, `docs/DIVERGENCE.md:125` `:737` — upstream's
  "same answers on every start", not ported), or a mechanism-scoped exact-window claim (the report's open
  questions 1/2 — see observations).

## Findings

### Nits (no action required to merge)

1. **`docs/USING.md:49` — the `"spec": 1` shorthand.** The recipe says "a request's `"spec": 1`", but the server
   reads the per-request spec only from the request's sampling `strata_tune` (`serve/server.py:2232-2234`;
   `docs/SETTINGS.md:854-857`, `:2441`) — a literal top-level `"spec": 1` in a request does nothing. The shorthand
   matches existing docs usage (`docs/SETTINGS.md:888`), and this is a user-facing recipe page, so
   `"strata_tune": {"spec": 1}` would be unambiguous.

2. **`docs/SETTINGS.md:2234` — "an evicted one answers from the RAM tier".** The give path's code says an evicted
   expert answers "from wherever the source keeps it — the mapped file tier ... as they do for every cache miss
   already" (`engines/qfn/src/program/generate.cpp:7154-7157`, `:14606-14607`): the RAM arena *or* the mapped file,
   not the RAM tier specifically. The row's core claim is right and matches the mechanism (a give evicts the
   cache's coldest residents, and where an expert sits changes which product computes it — the same rounding argument
   the page's own Repeatable answers section makes at `:530-533`); only the tier wording oversimplifies. The report
   itself flags this row as its open question 5.

3. **`docs/SETTINGS.md:128` — `SAGUARO_GLM_MULTI_MTP`, an MTP row the report does not mention.** "The kept tokens
   are meant to be the ones the batched step without drafts writes for the same samples" is a hedged
   drafting-answer-identity claim, and the row's caveat attributes run-to-run differences only to the expert tiers'
   timing — not to the ruling's window-width near-tie flips (this setting's verify window carries the token plus up
   to 7 drafts as consecutive rows, `:128`). The hedge ("meant to be", "compare greedy answers on your own prompts
   before relying on exactness") keeps it from being an unqualified claim, and the advice it gives is directionally
   the ruling's, so this is a gap in the report's "every doc line" coverage rather than a wrong line — but it is
   absent from both the changed list and the intentionally-left list in REPORT §4.

### Observations (deferrals the report surfaced; the manager's calls)

- **`docs/SETTINGS.md:2231-2232`** — `SAGUARO_FAST_LANE` and `SAGUARO_PIPED_MTP` both end "The same tokens" and
  both run verify windows carrying drafts; per the ruling's mechanism an unqualified sameness claim there is at
  least arguable. The report left them and flagged them (open question 3) rather than deciding — defensible, but
  it wants a ruling of its own.
- **The report's open questions 1, 2 and 4** (METAL.md:58-62 and INKLING2.md:358 exact-window claims kept as
  mechanism-conditional — code-backed at `src/ik2/metal/kernels/ik2.metal:245` but with no Metal
  window-vs-one-token test; METAL.md:156-157 left as the factual report of the strict `got == ref` gate at
  `src/metal/metal_model_test.cpp:427`; released release-notes history untouched) are all reasonable deferrals.
  The INKLING2.md note added at `:625-627` correctly scopes the two "bit-identical" table cells (`:619-620`) to
  the exact window, and MODELS.md / INKLING2-MINI.md's "bit-identical in the measured runs" match the 2026-11-22
  exact-window measurement record at `docs/INKLING2.md:629-631`.

## GPU tests left to the manager (none run here — this review was CPU-only)

Standing, as REPORT §5 lists them:

1. The 12-05 measurements behind the ruling (native MTP 1/200, DMTP 4/200 near-tie flips) — the doc numbers were
   not re-run.
2. The METAL parity gates (`metal_model_window` / `metal_model_big_window` / `metal_model_mtp` /
   `metal_model_big_mtp`): the gate requires `got == ref` (`src/metal/metal_model_test.cpp:427`); whether it should
   tolerate near-tie flips on real text is a GPU/test decision.
3. The Inkling-2 / Inkling-2-Mini exact-window "bit-identical in the measured runs" claim (the
   `REPORT-ik2-draft-gain.md` mix) — past GPU measurement, not re-run.
4. A Metal A/B of window output vs one-token output to confirm or refute `docs/METAL.md:58-62` (no such test under
   `src/ik2/metal/tests`).

*REVIEW-RESULT.md is excluded by the shared `.git/info/exclude` per repo convention; it is force-added here, the
house way (precedent `bf03957de`, `c29c80645`).*