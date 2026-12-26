MERGE-WITH-NITS

## Findings

### High
None.

### Medium
None.

### Nits
- Stray-prefix resolution is broader than doubled-namespace only: `serve/glimmer_encoding.py:384-394` and `serve/mistral5_encoding.py:294-302` resolve any dotted name whose leaf is unique (e.g. `x.light` -> `home.light`, asserted at `serve/test_glimmer_encoding.py:366`), not only a repeat of the offered namespace. This is the leaf-unique reading of PLAN item 2, and namespaced doubling (`home.home.light`) needs the leaf rule, but the coder's own open question (`REPORT-gl-tool-name-142.md:67-70`) flags it; restrict the prefix if the manager wants doubling only.
- Mistral namespace-shaped tools are untested: `_offered_names` handles `type: "namespace"` at `serve/mistral5_encoding.py:281-286`, but `serve/test_mistral5_encoding.py:433` exercises ambiguity only with a flat dotted name, not a namespace entry (Glimmer's namespace shape is covered at `serve/test_glimmer_encoding.py:331-370`). The code mirrors `_schema_map` at `serve/glimmer_encoding.py:696-711`, so the risk is low.
- `_offered_names` diverges from `_schema_map` on malformed/duplicate tools: it skips `name is None` (`serve/mistral5_encoding.py:285,289`) and preserves duplicates in a list, so a duplicated offered name makes `_resolve_name` (`serve/mistral5_encoding.py:301-302`) see two matches and leave the name unchanged, where Glimmer's dict keys deduplicate (`serve/glimmer_encoding.py:696-711`). Only malformed/duplicate tool lists are affected.

## Checks
- Correctness: offered names and dotless names return unchanged via the early return at `serve/glimmer_encoding.py:390` and `serve/mistral5_encoding.py:298`; a shared leaf stays unchanged (`serve/test_glimmer_encoding.py:371-375`, `serve/test_mistral5_encoding.py:433-437`). Glimmer resolves only at the complete `invoke_attr` tag (`serve/glimmer_encoding.py:537-550`), and the header recipient only selects tool vs. text (`serve/glimmer_encoding.py:655-682`); Mistral resolves only when `[ARGS]` completes the name (`serve/mistral5_encoding.py:392-397`). The corrected Glimmer name feeds the parameter-schema lookup via `self.tname` (`serve/glimmer_encoding.py:551,556`).
- Feature-off / unchanged paths: no switch was added; correctly written names take the same path as before. No locks, threads, or stdout changes. No generated file touched (`serve/qfn_engine.py` untouched).
- Prompt/template (PLAN item 1): `_render_tool_defs` writes a namespace member once as `ns.member` (`serve/glimmer_encoding.py:230-231`) and `_render_atem` writes the name as given (`serve/glimmer_encoding.py:139`); the doubling examples are in the template text at `serve/glimmer_encoding.py:186-196`.
- Scope/secrets: diff is six files, Python and tests only; no CUDA/HIP code, so no CUDA/HIP build is owed; no outside-repo paths or secrets in the diff.
- Tests run (one at a time, CPU only): `python -m unittest serve.test_glimmer_encoding` — 38 tests OK; `python -m unittest serve.test_mistral5_encoding` — 34 tests OK. No GPU tests owed; none run.

## Plan conformance

| Item | Status |
|---|---|
| 1. Find the Glimmer tool-call parser and prompt template; by reading and tests, whether our code can double a name (namespace + name, tool without a namespace, two calls in one answer, streaming cuts) | done (commit `0c9fb5bcad`, `767f55e1b9`) |
| 2. Model writes it: resolve a non-offered name only when its last part unambiguously identifies one offered tool; otherwise leave unchanged; never guess between two tools | done (commit `0c9fb5bcad`) |
| 3. Tests for all of these, streaming and not, also for NemoChonk's parser if it shares the code | done (commit `767f55e1b9`) |
| Finish with REPORT-gl-tool-name-142.md | done (commit `4f7dd41213`) |

Rules checked: none touched
