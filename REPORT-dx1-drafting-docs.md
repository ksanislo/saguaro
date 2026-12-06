# REPORT — dx1-drafting-docs

Branch `saguaro/q1-dx1-drafting-docs` (worktree `/data/llm/saguaro-q1-dx1-drafting-docs`), base `787351163`
(`saguaro/dev`). Carried out `PLAN-dx1-drafting-docs.md`: correct every doc line claiming MTP/drafting "does not
change answers" or is "exact", state the 12-05 ruling plainly once, and get `tools/test_*doc*` green.

All work was CPU-only and docs-only. Every test run used the house venv `/opt/llm/saguaro/.venv/bin/python`, one
module at a time; none of the six doc modules starts an engine or touches a GPU. No CUDA/HIP test binary was built
or run, no engine was executed, no `nvidia-smi`. Only worktree-relative paths were read or written (the one
exception the plan allows: the venv interpreter). Temp/run logs went under `scratch/` (gitignored). `serve/qfn_engine.py`
was not edited. No sub-agents were used.

---

## 1. The ruling the docs now state

Drafting **proposes**; the verify step **decides**. An answer produced with drafting on is *near-identical* to plain
greedy but **not bit-identical**: a verify window's rows are not the same bits as single tokens (within ~4.9e-6), and
where two tokens nearly tie, a window of another width can pick the other one. Measured 12-05: native MTP differs on
1/200 and DMTP on 4/200 near-tie tokens. **Repeatable answers = drafting off** (plus `SAGUARO_ELASTIC_SLOTS_GIVE=0`,
since the give path evicts/refills experts and can part a greedy answer). This is stated once, plainly, in
`docs/USING.md`; the other pages point at it or were corrected to match.

## 2. What changed

### 2.1 The one canonical statement — `docs/USING.md` (commit `00a45be7f`)

A new **Repeatable answers:** bullet after the Tuning bullet (`docs/USING.md:45`): drafting proposes and verify
decides, answers are near-identical but not bit-identical (near-tie flips), and the repeatable recipe is drafting off
+ `SAGUARO_ELASTIC_SLOTS_GIVE=0`. Links to the `SETTINGS.md#repeatable-answers` section (heading confirmed at
`docs/SETTINGS.md:494`).

### 2.2 `docs/SETTINGS.md` drafting claims (commit `7f28c35a2`)

- Rewrote the "Drafting itself does not change the tokens" paragraph under `## Repeatable answers` (`:524`-ish) to
  the ruling (propose/decide, near-tie flips, the 12-05 measurements, the repeatable recipe).
- Qualified the `SAGUARO_GLM_MTP_DECODE` row and dropped the "- drafting does not change what is penalized" clause
  from the penalties paragraph (re-wrapped).
- Qualified `SAGUARO_DS4_DSPARK_CUM`, `SAGUARO_DS4_DRAFT_COST`, `--suffix-draft`, the MiniMax `--dspark` row, and
  `SAGUARO_ELASTIC_SLOTS_GIVE`. The give-path qualification is the one **non-drafting** line I changed: the give path
  evicts and refills experts (`engines/qfn/src/program/generate.cpp:14580`-`:14630`, the `evicted`/`refilled`
  counters), so it can part a greedy answer — and the `USING.md` recipe references it, so it had to be right.

### 2.3 The remaining pages + CHANGELOG (commit `716f4e582`)

Corrected the drafting answer-identity claims to the ruling on: `docs/METAL.md` (the decode paragraph `:125`-`:131`),
`docs/FEATURES.md`, `docs/MODELS.md` (the DFlash2 bullet and the Inkling exact-window cell), `docs/TUNING.md`,
`docs/DGX_SPARK.md`, `docs/AMD_SAGUARO.md`, `docs/INKLING2.md` (a note after the drafting-defaults table,
`:625`-`:627`, scoping the two "bit-identical" cells at `:619`-`:620` to the exact window), `docs/INKLING2-MINI.md`,
`docs/NEW-MODEL-CHECKLIST.md`, `docs/DIVERGENCE.md` (item 13), and a new bullet in `CHANGELOG.md` under
`### Saguaro 1.3.2 (unreleased)`.

### 2.4 Fixing a pre-existing red doc test (commit `444cd6b1d`)

`tools/test_settings_doc.py` was **red at the base commit**, before any of my edits:
`test_server_and_installer_reads_are_documented` failed with
`SAGUARO_UPDATE_REEXEC (saguaro.py)` — a setting with no `docs/SETTINGS.md` row. Proven pre-existing: the base
`docs/SETTINGS.md` has zero occurrences of the name, `git log -S SAGUARO_UPDATE_REEXEC -- docs/SETTINGS.md` is empty
(no commit ever added a row), and the setting was introduced by `0910c2318` ("update: continue as the checked-out
version's saguaro.py"), which changed `saguaro.py` + `CHANGELOG.md` + `tools/test_update_cli.py` but no doc page.
What it is: the internal re-exec guard in `do_update` — `saguaro.py:3629` reads it, `:3637` sets it to `1` before
`os.execv` of the new version's `saguaro.py`, so the moved checkout's own update rules apply to this update and a
second re-exec does not happen. The plan's completion criterion is "tools/test_*doc* green", which is unreachable
while this row is missing, so I added the minimal accurate row beside `SAGUARO_SUPERVISOR` (both about supervised
installs / the `--update` path). No other change. **This is the only edit outside the drafting scope.**

## 3. Tests run and results

Run one at a time with `/opt/llm/saguaro/.venv/bin/python`; the glob `tools/test_*doc*` matches exactly these six
(confirmed with `find tools -name "test_*doc*"`).

| module | result |
|---|---|
| `tools/test_api_doc.py` | OK (4 tests) |
| `tools/test_docs_new_engines.py` | OK (7 tests) |
| `tools/test_docs_testing.py` | OK (4 tests) |
| `tools/test_models_doc.py` | OK (6 tests) |
| `tools/test_settings_doc.py` | OK (5 tests) — was red at base; green after `444cd6b1d` |
| `tools/test_tuning_doc.py` | OK (3 tests) |

All six green at HEAD `444cd6b1d`. Working tree clean.

## 4. Intentionally left as-is (with reasons)

These lines matched a grep for "exact / same tokens / same answers" but were deliberately **not** changed:

- **Released history** — `CHANGELOG.md` released sections and `docs/release-notes-*.md` (e.g.
  `docs/release-notes-1.2.9.md:13` "exact: the same answer as without drafts"). Historical record of what shipped;
  the plan scopes the CHANGELOG edit to the unreleased section. Rewriting released notes would misreport history.
- **`docs/METAL.md:58`-`:62`** (Inkling-2-Mini): the window "checks them through the one-token kernels' own bodies,
  so greedy answers are token for token the same as without drafting". Left because it is mechanism-conditional and
  code-backed (`src/ik2/metal/kernels/ik2.metal:245`, `:191`, `:462` — the window runs the one-token kernels' own
  bodies), does not hit the plan's grep terms, and the ruling's 12-05 measurements do not cover the Metal engine.
- **`docs/METAL.md` parity table** (`:156`-`:157`): gates "tokens = plain decoding's", results "equal". Left because
  the table reports test gates/results, and `src/metal/metal_model_test.cpp:427` really does require token equality on
  the synthetic fixture. Whether the gate should tolerate near-tie flips on real text is a GPU/test decision
  (open question 1), not a doc edit.
- **`docs/INKLING2.md:358`** "**Drafting on = drafting off.**" — the exact-window mechanism paragraph; it is
  self-limiting (contrasts `SAGUARO_IK2_BLOCK_EXACT=0` and `SAGUARO_IK2_WINDOW_CHECK`) and accurate for the exact
  window. The note added at `:625`-`:627` scopes the table's two "bit-identical" cells to the exact window.
- **Non-drafting "same tokens/answers" rows in `docs/SETTINGS.md`** — claims about scheduling / kernels / placement,
  not about drafting: `SAGUARO_GLM_CPU_CONCURRENT` (`:82`), `SAGUARO_GLM_KDA_GRAPH` (`:84`),
  `SAGUARO_GLM_SPEC_CANCEL` (`:164`, a scoped measurement), `SAGUARO_IK2_RECENT` (`:271`), `SAGUARO_IK2_WLEND`
  (`:273`), `DS4_DSPARK_LAZY` (`:1018` — LAZY does not change the verified window width), `SAGUARO_DS4_MULTI_ATTN`
  (`:784`), `SAGUARO_MM3_GRAPH` (`:2093`), `SAGUARO_SLOT_ADMIT` (`:2223`), `SAGUARO_FAST_LANE` / `SAGUARO_PIPED_MTP`
  (`:2231`-`:2232`), and the QFN table meta-line (`:2205` "the rest are exact"). See open question 3.
- **`docs/FEATURES.md:686`** and **`docs/DIVERGENCE.md:125`, `:737`** — "same answers on every start" is the name of
  an upstream GLM feature that was explicitly *not* ported; it is a proper-noun reference, not a drafting claim.

## 5. GPU tests / verification left to the manager

I ran no GPU work. These are the GPU-side items this change touches or leaves open, for the manager to run:

1. **The 12-05 measurements behind the ruling** — native MTP 1/200 and DMTP 4/200 near-tie token flips. The doc
   numbers are taken from the plan/ruling; they were not re-run here (GPU required).
2. **METAL parity gates** — `metal_model_window` / `metal_model_big_window` / `metal_model_mtp` /
   `metal_model_big_mtp`. The gate requires `got == ref` tokens (`src/metal/metal_model_test.cpp:427`). On real text
   with near-ties, drafting-on vs plain could flip a token; whether to relax the gate (or keep it strict on the
   synthetic fixture) is a GPU/test decision. The docs were left matching the current gate.
3. **Inkling-2 / Inkling-2-Mini exact-window claim** ("bit-identical in the measured runs", `REPORT-ik2-draft-gain.md`,
   the 15-request mix). Mechanism is code-backed; the past GPU measurement was not re-run.
4. **`docs/METAL.md:58`-`:62`** (Metal one-token-kernels-body claim). There is no window-vs-one-token test under
   `src/ik2/metal/tests`; a GPU A/B on Metal comparing window output to one-token output would confirm or refute it.

## 6. Open questions

1. **METAL parity table** (`:156`-`:157`): relax the gates to tolerate near-tie flips, annotate them, or leave as the
   factual report of the current strict gate? (Left untouched.)
2. **`docs/METAL.md:58`-`:62`** and **`docs/INKLING2.md:358`**: is the mechanism-conditional phrasing enough, or
   should they also be qualified toward the ruling? (Left untouched.)
3. **`docs/SETTINGS.md:2205`** meta-line ("the rest are exact") and the `FAST_LANE`/`PIPED_MTP` rows: apply the
   near-tie rule there too, or are they correctly scoped as scheduling-scope claims? (Left untouched.)
4. **Released release notes / CHANGELOG sections**: confirm the scoping decision to leave released history untouched.
5. **`SAGUARO_ELASTIC_SLOTS_GIVE`**: the one non-drafting line I qualified (because the `USING.md` recipe references
   it and the give path evicts/refills experts). Worth a second look to confirm the wording matches intent.

## 7. Commits

| commit | what |
|---|---|
| `00a45be7f` | `docs/USING.md`: the one canonical "Repeatable answers" statement |
| `7f28c35a2` | `docs/SETTINGS.md`: correct the drafting answer-identity claims to the ruling |
| `716f4e582` | `docs`: correct the remaining pages + `CHANGELOG.md` (unreleased section) |
| `444cd6b1d` | `docs/SETTINGS.md`: row for `SAGUARO_UPDATE_REEXEC` (fixes the pre-existing red `test_settings_doc`) |

Diffstat vs base: 13 files changed, 57 insertions(+), 34 deletions(-). `saguaro.py` untouched by all four commits
(`git diff 787351163 HEAD --name-only` shows only docs + CHANGELOG).

*This report is force-added: `REPORT-*.md` is excluded by repo convention (`.git/info/exclude`), and the task asks
for this report to be committed (precedent: `3bcd9c2af`).*