# REPORT-gl-small-142

All three follow-ups (ref/FOLLOWUPS-141.md lines 102-104) were already fixed on this branch's base
(saguaro/q1-int-141k). No production code was changed; one missing test was added.

## 1. host-unseen-card — already fixed, skipped

`d16f379e3b` (ancestor of HEAD): `app/model_host/host_plan.hpp:226` `invisible_cards()` names a card
this process cannot see ("card 2 is not visible to this process", naming the `CUDA_VISIBLE_DEVICES` /
`HIP_VISIBLE_DEVICES` setting that hides it, or "the machine has no such card"); `app/model_host/host_main.cpp:729`
(`--plan`) and `:778` (serve load) stop on it instead of printing "0.00 GiB room - SHORT". The
settings-file path flows through the same `a.devices`, so the `gpu` + `devices` config case is covered.
Test: `serve/test_model_host.py:1114` `test_an_invisible_card_is_named_not_short`.

## 2. gl-cached-usage — already fixed, one missing test added

Fix: `37f9e9e0bd` — `serve/model_host.py`'s drain books the `bdone` the drain reads, so a turn the
server leaves at the stop token (before the `bdone`) still reports its figures. The cause was not
tools per se: any self-ending turn lost `engine.last` when the generator was closed early; the
streamed-with-tools test (`8c2a64385b`) pinned the streamed shape. The non-streamed (collected)
shape with tools and a stop-ended turn was untested.
Added `test_a_non_streamed_two_turn_chat_with_tools_reports_its_reused_tokens` in
`serve/test_model_host.py` (commit `4b97dda97f`). Verified it fails with the drain `book` removed
(cached_tokens 0) and passes with it. A scratch probe also confirmed the tools prompt itself
differs from a no-tools prompt, so a 0 after switching tool lists is genuine, not a reporting bug.

## 3. gl-tool-name — already fixed, skipped

Fix: `01bd265cb7` — `serve/glimmer_encoding.py:537` `AtemRewriter`: an invoke name the tool set does
not have whose last dotted component is a tool (`read.read` for `read`) is read as that tool; the
doubling is the model's habit, not the parser's (the parser never adds a namespace; the header
recipient is likewise only a state switch). Unknown names stay as written. Test:
`serve/test_glimmer_encoding.py` `test_a_namespace_the_tool_has_not`.

## Tests run (CPU only, one module at a time)

- `serve.test_model_host.HostFakeCardsTest.test_an_invisible_card_is_named_not_short` — OK
  (CPU build of `saguaro-model-fake` + `nemochonk_model_run`, nemochonk fixtures generated via ctest).
- `serve.test_model_host.HostServerTest` cached-tokens trio (non-streamed stop, streamed with tools,
  new non-streamed with tools) — 3 OK (CPU build of `saguaro-model-toy`; `SAGUARO_HOLD_DIR` pointed
  at an empty `scratch/` folder, as the live card hold would otherwise refuse the test server).
- `serve.test_glimmer_encoding` — 36 OK.
- HIP / CUDA: not applicable — no GPU code changed (Python test only).

## GPU tests owed to the manager

None added; the existing card runs are unaffected (no production code changed). For completeness,
`bench/gl-speed1/ag2-glimmer` (opencode against Glimmer) should show non-zero `cached_tokens` on
second and later turns with tools, streamed and not — the CPU toy evidence above covers the
reporting path, not the real model's prefix reuse.

## Open questions

- Whether opencode's tool list ever changes between turns of one conversation (a deferred
  `tool_search` load, an MCP tool appearing): a changed system-prompt prefix legitimately reuses 0.
  If that is the remaining opencode symptom, it is a prompt-stability matter, not usage reporting.
