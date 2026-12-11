# REPORT-context-panel-idle - the Monitor's Context panel counts what the engine holds now

Base: `saguaro/q1-int-136d` at 303dcafa5e, this worktree's branch `saguaro/q1-context-panel-idle`.
Plan: PLAN-context-panel-idle.md, including its ADDENDUM 12-10 22:30 (the parked token figure). No GPU was run of
any kind: no engine build, no card test, no nvidia-smi, no CUDA/HIP test binary. All tests are CPU-only, run with
`CUDA_VISIBLE_DEVICES=` hidden, one module at a time. serve/qfn_engine.py is untouched: the engine's new
`parked_tok=` figure rides the VRAM lines, which the driver already collects generically. PLAN-context-panel-idle.md
stays uncommitted (the house way); this report is committed per the run instruction, by named-path force-add past
the shared info/exclude that names REPORT-*.md (the way int-136c's and int-136d's reports went in), which leaves
tools.test_repo_tidy red on this file alone until the next merge drops it.

## 1. What changed

- **594895de26** - the engine (QFN) reports the parked conversations' positions (the ADDENDUM).
  `engines/qfn/include/strata/core/conversation_cache.hpp`: a `tokens_live_` atomic moved beside every `bytes_`
  site - `put()` accumulates the entry's `live.ids.size()`, `drop` / `evict_oldest` / `take` / `drop_superseded` /
  `clear()` give it back - with `parked_tokens_live()`, the same cross-thread shape and the same exclusions as
  `parked_bytes_live()` (the retained K/V waiting for the next park is in neither).
  `engines/qfn/src/program/generate.cpp`: both VRAM lines - the start-up's and the PLAN-vram-live beat's
  re-print - carry `parked_tok=` beside `parked=`, and the beat's per-card fingerprint tracks it, so a park
  re-prints its line like any split move. The bytes over-state the positions (a parked image carries checkpoints
  and n-gram state beside its K/V): mortar 12-10's page showed 1,009,302 parked tokens where the engine parked
  758,306 (its log line), because the server divided bytes by kv_bytes_token.
  `engines/qfn/src/core/conversation_cache_test.cpp` pins the counter through put / eviction / drop / take /
  drop_superseded / clear.
- **b9d5a6e97d** - the server counts what the engine holds now.
  `serve/server.py` `Service._engine_context`: Used sums only the rows with a turn - an idle row is what the
  engine does NOT hold (it parked it: the PARKED figures, never counted twice; or it saved it on disk and gave the
  K/V back: counted in neither). That was mortar 12-10's 3,729,760 shown where the engine held 690K live and one
  park. Used may never claim past what the engine reports it holds - its lines' `kv` + `kv_ram` - so a row the
  engine has let go is trimmed to them: used + parked never exceed the engine's own figures. The parked positions
  are the engine's `parked_tok=` figure and never bytes / kv_bytes_token; an engine that does not report it claims
  no positions and FREE counts nothing off.
  `serve/server.py` `Service._convs_list`: an idle row keeps `context_used` but carries no
  `cache_vram_bytes` / `cache_ram_bytes` - the Monitor's Cache column then reads "–" (monitor.js renders the
  zero/absent as "–"), and the session summary keeps its last confirmed figures (`_conv_summary` only overwrites
  on a non-None). Claiming the idle rows' cache was the same bug, row by row.
  `serve/gpu_map.py`: `parked_tok` joins `ENGINE_WIDE` (the engine's figure on every card's line; merge() keeps
  it as it stands, never sums it).
  Tests: the plan's five cases plus the no-`parked_tok` fallback and the held-cap trim
  (`serve/test_context_panel.py`, new `IdleRows` class; the `vram_line` fake grew `kv_ram` / `parked_tok` /
  `parked_n` / `park_budget`), the park-budget fields follow the engine's figure (`serve/test_park_budget.py`;
  `park_line` passes `parked_tok` through, and the engine-without-the-fields case now asserts bytes alone), and
  the rows' claims (`serve/test_conversations.py`: a new idle-row test, and the summary-ride test rewritten to
  the new rule - the split rides the summary while the row runs and stays confirmed once idle).

## 2. How the plan's lines were read

- "Count only conversations the engine holds now - live in a slot / the main context, or parked (parked= is
  already separate: never count one twice). One saved only on disk counts in neither." The server cannot tell a
  parked row from a disk-saved one (the engine does not say which conversation is where - see open question 1),
  so the conservative reading is taken: every idle row is out of Used, the parked aggregate stays the engine's.
- "The same error is in each idle row's cache_vram_bytes / cache_ram_bytes: show those only for what is held,
  else 'on disk'." An idle row shows no cache claim. The literal "on disk" label is NOT set per row: the engine
  reports no per-conversation identity (the `sess_event=` lines in session_dir.cpp carry no conversation id, and
  the VRAM lines are aggregates), so labelling a specific idle row "on disk" would print what the engine did not
  say - the same class of claim as the bug. The ADDENDUM 5 "On disk" badge (monitor.js `convState`) stays
  available for when the engine can attribute (open question 1).
- "Where the engine does not say which conversation is where, use what it does report (kv_ram, parked, slot
  lines) and never print more than that. Used + parked may never exceed what the engine reports." The cap uses
  the engine's current-held figures: sum of the merged lines' `kv` (the K/V on the cards) plus the largest
  `kv_ram` (the streamed host copies, engine-wide like `kv_ram_room`). When the summed live rows claim more than
  that, they are trimmed to it (proportionally, so the VRAM/RAM split still adds up). The cap only fires when
  the engine reports a positive held figure; an engine reporting neither is untouched.
- ADDENDUM: "Use the parked token count the engine logs/reports, not bytes / kv_bytes_token." The engine did not
  report an aggregate parked-token figure anywhere the server reads, so 594895de26 adds it to the VRAM lines (the
  established PLAN-context-panel channel); the server takes it when present and claims nothing when absent. The
  derivation is gone: no code path divides parked bytes by kv_bytes_token any more.

## 3. Tests run and their results (all CPU-only, one at a time)

- `engines/qfn/src/core/conversation_cache_test.cpp`, standalone: `g++ -std=c++20 -Wall -Wextra -I
  engines/qfn/include` (no warnings) -> 4864 checks passed, rc 0 (4855 before this branch; the 9 new are the
  counter pins). The generate.cpp printf changes are NOT compiled here (no engine build on this box) - the
  manager's gate (section 4).
- `serve.test_context_panel`: 22 ok - the plan's five cases (the mortar exact case with the plan's own figures:
  690,000 used, 10,658,239,596 parked bytes, 758,306 parked tokens, 2 slots x 1M; 2 slots busy; parked only;
  nothing loaded; an engine without RAM streaming), plus the no-`parked_tok` fallback, the held-cap trim
  (78,914 = 1 GB / 12672), and the three pre-existing tests that pinned the derived-tokens behaviour updated to
  the engine's figure.
- `serve.test_park_budget`: 18 ok.
- `serve.test_conversations`: 37 ok.
- `serve.test_right_now`: 7 ok (the "Now" rows' cache bytes are `_chats_list`'s and untouched).
- `serve.test_priority`: 101 ok (its `_convs_list` rows carry priority fields only).
- `serve.test_read_rate`: 35 ok.
- `serve.test_conv_titles_ui`: 7 ok (the page logic; no monitor.js change was needed - it already renders a
  missing cache figure as "–" and a missing parked token count as "–" with a stand-in bar width).
- `serve.test_dashboard`: 102 ok.

## 4. The manager's card list (the GPU work left owed)

- The engine build: generate.cpp changed (two printf sites + the beat fingerprint + the `parked_tokens_live()`
  calls) and was never compiled here - the sm_75 gate build and the HIP/CUDA builds are the manager's. The header
  change is verified by the standalone conversation_cache_test build; conversation_cache_test also rides the CI
  cpu-ctest recipe.
- On-card, the mortar reproduction: with one running conversation, idle rows and one parked conversation, the
  panel should read Used 690K (not 3,729,760), Parked 758,306 tokens (not 1,009,302) with the engine's parked
  bytes, the idle rows' Cache column "–", and a park re-printing its card's line (the fingerprint now tracks
  `parked_tok=`).
- The other engines' VRAM lines (GLM / MiniMax / DeepSeek - not in this tree): they report no `parked_tok=`, so
  their Parked segment shows bytes and conversations with "–" positions. If DeepSeek's RAM slot store can expose
  its parked token figure (its `set_parked_bytes` publish path), the same field name would light it up; out of
  scope here.

## 5. Open questions

1. **Per-conversation "on disk" (the plan's "else 'on disk'")**: not implementable honestly today - the engine's
   session events (`sess_event=parked/dropped/restored/wrote`, session_dir.cpp) carry no conversation id and the
   VRAM lines are aggregates, so the server cannot say WHICH idle row is on disk, parked, or held in a slot. The
   row claims no cache instead. To light the ADDENDUM 5 badge per row, the engine would need to attribute (a
   conversation id on the sess events, or a per-session held/disk flag in `sess_json=`).
2. **Idle-in-slot conversations** (QFN with `INFO slot_keep=1`: the engine keeps an idle conversation's K/V in a
   slot): under-counted in Used by design - the server cannot tell them from parked/disk rows, and the plan's
   rule is "never print more than that". If they should count, the driver's per-slot held state would need to
   reach /metrics per conversation.
3. **Queued (`waiting`) rows still count in Used** (pre-existing behaviour, the plan targets idle rows): a
   waiting request's context is not at the engine yet. Left alone; flagged here because the same
   "holds-now" reading would exclude them.
4. **The cap is loose by design when `kv` is a carve** (QFN's session carve is a budget, not a current-usage
   figure): it fires only on a genuine over-claim (a stale row past the engine's reported held bytes). If a
   future engine reports `kv` as usage and a live row legitimately exceeds it, the trim would hide the live row -
   the engine's figure wins, per the plan.
5. **CHANGELOG**: the plan did not name one and this is a Monitor/engine-figures fix; no line was added. The
   manager may want a line under the unreleased heading when the engine build lands.