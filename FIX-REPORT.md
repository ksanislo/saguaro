# FIX-REPORT.md — gl1-4-server-family, fixes for REVIEW-RESULT.md (FIX-FIRST verdict)

Fixes for the review of ba4dc3f9..e33614b2, on top of e33614b25. Three commits: f84ab5df9 (Finding 1),
39de58e62 (Finding 2), 8407ec068 (nit 5). CPU only throughout; no GPU, no engine, no card touched.

## Finding -> what changed (or why not)

### Finding 1 (FIX-FIRST) — the port diverged from the pinned jinja on deferred namespaces with an explicitly eager
### member — FIXED (f84ab5df9)

`serve/glimmer_encoding.py`, the namespace flags loop (the first member loop in `_render_tool_defs`): the
deferral flag is now read from the member's FUNCTION — `mfn = (m.get("function") or m)`, then
`d = mfn.get("defer_loading")` — exactly as the pinned jinja reads it (`tools/glimmer/chat_template.jinja:118`:
`(m.function if m.function is defined else m).defer_loading`) and as the port's second member loop already did
(`serve/glimmer_encoding.py:223,226`). Before, the first loop read the flag from the member WRAPPER, so a wrapped
member (`{"function": {..., "defer_loading": false}}` — the shape the client path produces, `serve/frontend.py`
passing namespace tools and their members through as sent) never set `any_eager`, and every member of a deferred
namespace rendered deferred where the jinja keeps the eager member's full schema.

The change is contained as the review prescribes: only the diverging class is altered (a deferred namespace plus a
wrapped member whose function carries `"defer_loading": false`); bare members are untouched (there the wrapper IS
the function, so the two reads coincide) and shapes without the flag are untouched (the flag is absent either
way). Non-dict members keep the port's degenerate lenience (`d = None`).

Verified: `scratch/gl14_fix_probe.py` (probe, not committed) renders the diverging shape — deferred namespace,
wrapped eager member — through the pinned jinja and the port in both `deferred_render_mode`s: DIVERGE before the
fix (name+desc: the jinja emits the eager member's full schema, the port emits nothing; name only: the jinja
emits the full schema, the port emits the `[deferred: ...]` annotation), AGREE after, in both modes. The
plan-named module still passes (below), so the 18 agreeing shape-classes are untouched.

### Finding 2 (FIX-FIRST) — both deferred fixtures placed `defer_loading` on the wrong object — FIXED (39de58e62)

`serve/test_glimmer_encoding.py`:

- `NS_DEFERRED`'s `ship` member: `"defer_loading": False` moved out of its `parameters` dict (where it was a
  sibling of `type`/`properties`, read by neither jinja nor port) onto the function dict, beside `name` /
  `description` / `parameters`. The "deferred namespace" parity cases (both modes) now exercise the documented
  eager rule: `buy` inherits the deferral, `ship` is explicitly eager.
- `DEFERRED`'s `tool_search`: same move (`"defer_loading": True` onto the function). The "deferred flat" case now
  renders the deferred annotation in both jinja and port instead of a full schema — it is a deferred-tools case
  now, as the plan's test bullet requires.
- Added `NS_EAGER` — a deferred namespace with three members covering both read paths of the fix: `haul`
  (wrapped, no flag — inherits the deferral), `track` (wrapped, `"defer_loading": False` on the function — the
  Finding 1 shape), `scan` (bare, the flag on the member itself). Two new `PARITY` cases run it in both modes:
  "deferred namespace eager member" and "deferred namespace eager member, name only".

Verified: the two fixed `NS_DEFERRED` cases are the regression net for Finding 1 — with the pre-fix port
restored (e33614b25) the parity test fails on exactly those two (the deferred namespace + wrapped eager member:
the port renders `ship` deferred, the jinja keeps its full schema — name+desc emits nothing for it, name only
emits the annotation), and passes with the fix. The `NS_EAGER` cases pass on both ports (their bare eager member
sets `any_eager` on either read path) and extend the coverage to the bare-member flag read. The deferred flat
case now defers; all 30 parity cases render identically in jinja and port. The parity table now holds 30 entries (the report's "Tests run" section, written at e33614b25, still
says 28 — the two additions are these).

### Nit 3 — the pin test normalises CRLF before the sha256 — RECORDED, no code change

The review notes this so the manager knows the pin sha is of the normalised file; it asks for no change. Recorded
here: `tools/glimmer/README.md` documents the normalisation, and on this tree the pinned file is LF-only, so the
raw sha256 equals the normalised one equals the pin exactly (`ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b
2d617af5f5be3` — verified both ways). The `.replace(b"\r\n", b"\n")` in `test_public_copy` is a no-op here and
stays as the checkout tolerance it is; a checkout that rewrites line endings would still pin the same content.

### Nit 4 — degenerate-input divergence (the port skips non-dict tools/members/parts where the jinja raises) —
### NO ACTION, per the review

The review states no action is required: the server renders through the jinja (a malformed client `tools` list
errors as before); the port's lenience only matters engine-side, and degenerate only. Left as is.

### Nit 5 — the report said #35191's cases "drop into the `PARITY` table as-is" — FIXED (8407ec068)

`REPORT-gl1-4-server-family.md`: the bullet now says the four cases in `ref/llamacpp-pr35191-test-chat.patch` are
parser test-chat cases (thinking disabled, tool_choice none) and drop into the test module's `PARSER` table (the
Parser suite), not the render-parity `PARITY` table — the template never sees `enable_thinking` or `tool_choice`;
the frontend translates them before rendering. The same bullet's `.ref/` (a directory that does not exist) is
corrected to `ref/`, which carries only the patch of the test-chat cases (the parser source is not vendored).

### The manager's PARITY-coverage check — nothing to fix

The review's check (the two #35191 shapes: thinking disabled, tool_choice none) verdict is "covered" at every
level they exist at; no change follows from it.

## Tests run (CPU only, one at a time, the plan-named modules only)

- `serve.test_glimmer_encoding` — Ran 28, OK (3.4 s), after both FIX-FIRST fixes: the 30-entry parity table
  (including the two new eager-member cases), the parser cuts, the server paths, the fake engine end to end.
- `tools.test_glimmer_tokenizer` — Ran 5, OK (0.2 s), unchanged by the fixes, run to confirm.
- `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` — 91 of 91 clean for gfx1201 (re-run after the
  fixes; the diff carries no C++, as before).
- `scratch/gl14_fix_probe.py` — the Finding 1 probe (jinja vs port on the eager-member shape, both modes);
  DIVERGE before the fix, AGREE after. Not committed (scratch/).

Not run: the regression modules (serve.test_families, test_inkling2_frontend, test_ik2_streaming,
tools.test_maya_quants, test_maya_own_quants, test_tokenizer_inkling) — not plan-named, and the fixes touch only
`serve/glimmer_encoding.py`'s namespace flags loop and the test module's fixtures/cases; the wiring and the
shared files are untouched (the diffs of f84ab5df9 and 39de58e62 are those two files alone).

## GPU / card checks left to the manager

None added. The fixes need no card time — CPU parity suffices, as the review states. The card-check list in
REPORT-gl1-4-server-family.md (the real GGUF's tokenizer, the template's ids against the real vocabulary, the
efforts on the real model, the parser against a real stream, the sampling) stands as the manager's.
