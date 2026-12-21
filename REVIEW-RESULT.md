# REVIEW-RESULT-nc-n1-7-setup

VERDICT: MERGE-WITH-NITS

Read-only review of `git diff c6823bbd27fa29cb0ed486c56b12f25f3c08cc26..HEAD` (8 commits: the 7 step commits
`34e6718f3`, `9a1ee5cb4`, `d0265958c`, `8e0bb75bd`, `f05781c90`, `b09c2cff2`, `58ef1fe24` + the report
`d53ef4853`; 8 files, +1579/-3) against PLAN-nc-n1-7-setup.md and REPORT-nc-n1-7-setup.md. No code edited.

## Findings by severity

### Correctness bugs

None found. setup.py's gate (`pinned()`, tools/nemochonk/setup.py:124-133) holds on name + exact int size +
64-hex lowercase sha256 with the license exempt by role; `entry()` refuses an unpinned pack naming the repos
(tools/nemochonk/setup.py:256-263); every figure in the catalog cross-checks against ref/gguf-headers-nemochonk.md
and my own arithmetic (pack download sums 58.74 / 244.64 GB, shard sums, experts splits, weights_bytes part
sums - all to the byte; importable sets 22 nano / 48 flash confirmed).

### Behaviour with the feature OFF

Unchanged. The diff adds files only (LICENSE.mistral5, ref/gguf-headers-nemochonk.md,
tools/nemochonk/models.json, tools/nemochonk/setup.py, tools/test_setup_nemochonk.py); `data/api-prices.json`
gains two entries whose `match` regexes (`nemo[-_.]?chonk[-_.]?nano|flash`, data/api-prices.json:77-93) fit no
other family's names (serve/test_savings.py's no-resolve list gains bare `nemochonk` and passes);
`serve/test_savings.py` changes are pure test additions - no assertion weakened or removed (diff verified).
No runtime/serve/engine path moves; `serve/qfn_engine.py` untouched (verified: not in the diff). No locks,
threads or stdout-interleaving surface added.

### Tests that really exercise the change

Yes: tools/test_setup_nemochonk.py reads the real catalog and the real price file (no stubs except the
deliberate synthetic unpinned/half-pinned catalogs, tools/test_setup_nemochonk.py:44-64, which test the gate's
holding side); serve/test_savings.py's resolution test reads the family's own catalog, so a rename there fails
until the price file follows (serve/test_savings.py:154-166).

### Generated files

`serve/qfn_engine.py` not in the diff - no generator rule touched.

### Paths / secrets

None outside the repo (setup.py builds everything off `__file__`; tests use tempfile). No secrets; the only
URLs are public huggingface.co resolve addresses at pinned revisions. `ref/` and the REPORT are force-added per
the house pattern (`e3d88a66f`'s .gitignore re-include verified: `git check-ignore` rc 1 for both).

## Nits (non-blocking)

- N1: `install_licenses()` compares only the destination's size, not its content
  (tools/nemochonk/setup.py:194) - a same-size, different-content stale copy would not be refreshed. The source
  is the fixed repo file, so the practical risk is nil; a content compare would be tighter.
- N2 (manager decision, already flagged in the report, not a coder defect): the plan's "MXFP4 (+BF16 parts)"
  / 59.90 GB label matches no published file (verified against the HF API and recorded in
  ref/gguf-headers-nemochonk.md:9-11); the BF16-dense layout exists only as unsloth UD-Q8_K_XL, carried
  importable. Whether it becomes an offered pack is the manager's scope call. Likewise the IQ2_M slot is filled
  by the Q2_K file (IQ2_M unpublished per Q12 revised + amendment `64dab8bca`) - recorded, importable sets
  unaffected.

## Checks re-run first-hand (CPU only)

| Command | Result |
|---|---|
| `python3 -m unittest tools.test_setup_nemochonk` | 23 tests OK |
| `python3 -m unittest tools.test_family_descriptors` | 20 tests OK |
| `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_savings` | 54 tests OK |
| `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` | 101/101 src + 82/82 engines/qfn clean for gfx1201, 0 FAIL |

CUDA build: the plan does not name it and the diff touches no CUDA/HIP source (Python/JSON/markdown only), so
there was nothing to build; the HIP syntax check was run regardless (above) and is clean. The report's four
test-run records match my re-runs exactly.

## Plan conformance

| Plan item (PLAN-nc-n1-7-setup.md) | Status |
|---|---|
| Published files only, no Saguaro-made quants (Q2/Q11); no recipe key, every others file externally pinned | done (`d0265958c`; test_no_saguaro_made_quant_q2_q11) |
| Nano: ggml-org MXFP4 | done (`34e6718f3`, `d0265958c`) - the plan's "(+BF16 parts)"/59.90 GB label verified stale against the HF API, correction on record (ref/gguf-headers-nemochonk.md:9-11), UD-Q8_K_XL carried importable, manager decision flagged (N2) |
| Nano: IQ2_M | done (`d0265958c`) - IQ2_M unpublished (Q12 revised + `64dab8bca`); the slot is filled by ggml-org's Q2_K file, recorded in the catalog + ref |
| Nano: unsloth UD-Q4_K_XL / UD-IQ2_XXS (Paul) | done (`d0265958c`; ud_q4_k_xl + ud_iq2_xxs packs, Paul's naming in `named` not the default's fill, `8e0bb75bd`) |
| Nano: the mmproj | done (`d0265958c`; every Nano pack carries the Q8_0 mmproj + the mtp) |
| Flash's published files beside Nano; both offered, the user picks (Q10 revised) | done (`d0265958c`; flash mxfp4 + q2_k packs, figures to the byte vs Q10 revised) |
| sha256 + revision pins read from the HF API, exact values written | done (`34e6718f3` ref file + `d0265958c` catalog; 5 repo revisions + per-file pins; tests cross-check against the fetched trees) |
| Fit through `--plan` from the GGUF header numbers in ref/ | done (`f05781c90`; footprint()/fit() carry the header figures, engine named as planner; the engine's own --plan --json is N1.1's, not this plan's) |
| Licence notice text (Mistral's licence) | done (`9a1ee5cb4` LICENSE.mistral5 verbatim; `f05781c90` notice() + install_licenses(), section 2's condition-2 clause) |
| The price-table entry | done (`b09c2cff2`; both geometries at OpenRouter's 2026-12-20 figures exactly; serve/test_savings.py carries the resolution side) |
| Per-host defaults stay TODO markers until the G3 rows exist | done (`8e0bb75bd`; per-host markers, redundant model-level default removed; is_default_filled() false everywhere) |
| Tests as gl1-6-setup's (pattern read from saguaro/q1-gl1-6-setup) | done (`58ef1fe24`, 23 tests; the house pattern files - tools/test_setup_hy4.py etc. - present and followed) |
| No downloads of weights, no card | done (HTTP metadata + GGUF header range reads only; no GPU touched - verified in the diff and the test runs) |
| Commits on the local branch | done (7 step commits + the report; push is the manager's) |

No required item missing or deferred by the coder. The two plan-label corrections (N2) are verified-stale plan
text, not skipped work: the closest published files are offered/importable and the decision is flagged for the
manager, who owns it.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; no runtime/engine/spec
surface added - setup-side data + Python only).

## GPU-side tests left to the manager (nothing here can run them)

1. Fit against a real card with the built `saguaro-nemochonk` engine's `--plan --json` (N1.1) - the fit
   authority once it ships; today's figures are the headers' own.
2. A download smoke test of a pinned pack (the gate + URLs exercised against the live HF tree).
3. The G3 rows themselves (per-host default picks, KL bar) - the manager fills the TODO markers after.

`tools/review_lint.py` run on this file: OK.