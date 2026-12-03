# REPORT — P4 step 1: priority-aware prompt reads in QFN (saguaro 1.2.9-dev)

Owner goal (12-03): keep the cards full with 8 conversations while one high-priority chat keeps near-solo speed.
This is the READ half (steps 2-3 of the broader P4 — row cap, drafting-to-high — come after). Everything is behind
`SAGUARO_PRIORITY_READS=1`, default OFF. No GPU touched, no path outside the worktree, one commit per numbered step.

Branch `saguaro/q1-p4-priority-reads`, base `saguaro/dev` @ `3191ad330`.

## What changed (4 commits)

### Step 1 — `high` end to end (API) — `73b804e99`
The three levels (high/normal/low), the request `priority` field, the `X-Saguaro-Priority` header and the per-API-key
priority/`max_priority` map already existed (R122 / 1.2.5). The new half is the **model-id suffix** for agents that
cannot set a request field (opencode's provider config, an OpenAI client pointed at a model id): `"<model>:high"` /
`:normal` / `:low`.
- `serve/server.py`: `model_priority_suffix(name)` reads a trailing `:high`/`:normal`/`:low` (case-insensitive;
  `:latest` and any other tag are left for the matcher). `apply_model_priority(req)` takes it off (so the loaded model
  still matches the bare name) and leaves `req["_priority_model"]`. `Service.check_request` reads it under the body and
  the header but **above** the key's and the config's default (the key's `max_priority` still caps it); it is also
  stripped before load-by-name matching in the three chat routes and defensively in `check_request` (idempotent).
  `priority_reads_on(env)` = `SAGUARO_PRIORITY_READS` (default off), the gate for steps 2-4.

### Step 2 — priority-aware reads in QFN (gap reads) — `6cd2121c7`
While any high request is decoding or reading, a lower-priority read (normal or low) runs **only in the gaps** — a
smaller chunk and a decode share that protects the high rows — and is **paused, keeping what it has read** (the
slot-keepread cut) the moment a high arrives; normal vs low keeps today's rule (the FIFO's); a high read is never
lowered or paused.
- New header-only, pure `engines/qfn/include/strata/program/priority_reads.hpp` (`decide(In, Cfg) -> Out`), in the
  `vlen_pause` / `fast_lane` idiom: no GPU, clock or environment. Knobs `SAGUARO_PRIORITY_READ_CHUNK` (default 0.5),
  `SAGUARO_PRIORITY_READ_DECODE_SHARE` (default 1.0). `SAGUARO_PRIORITY_READS` reaches the engine through
  `child_env`'s inherited environment; off, the engine never calls `decide()`.
- CMake: `priority_reads_test` registered by construction with the other header-only CPU tests.

### Step 3 — minimum share so low never starves — `3da2182de`
- Same header: `SAGUARO_PRIORITY_LOW_MIN_SHARE` (default 0.25) floors a low read's gap chunk to at least that
  fraction of a full chunk every turn it runs (never below one token), so a busy high slows a low read but never
  freezes it. 0 = off. Applies to low only. `low_floor()` states the rule.

### Step 4 — per-priority metrics — `ab47ba817`
So the 8-agent test can split the night's tally by priority:
- `serve/server.py`: every finished request is booked into a per-level bucket (high/normal/low) — written and read
  **tok/s** (off the sums), **read time**, and **queue waits** — pure helpers `prio_bucket`/`prio_note`/`prio_rate`/
  `prio_log` + `Service.prio_stats` + `Service._note_prio`, called from the done hook with the request's effective
  level (`request_priority`, so a `glm:high` id lands in the high bucket). Reported at `GET /metrics` as
  `totals.by_priority`, tagged on each `done:` line (`prio=high`, which `ref/tally.py` can grep), and one throttled
  INFO line (≤ 1 / 30 s) while `SAGUARO_PRIORITY_READS=1`. Off: the buckets still fill (harmless), no INFO line.

## Files
- `serve/server.py` (steps 1 + 4)
- `serve/test_priority_reads.py` (new — 24 tests, steps 1 + 4)
- `engines/qfn/include/strata/program/priority_reads.hpp` (new — steps 2 + 3)
- `engines/qfn/src/program/priority_reads_test.cpp` (new — steps 2 + 3)
- `engines/qfn/CMakeLists.txt` (register `priority_reads_test`)
- `CHANGELOG.md` (four 1.2.9-draft bullets)
- this report
- `serve/qfn_engine.py`: re-running `tools/saguaro/extract_qfn_engine.py` produces **no change** — `engines/qfn/serve/server.py`
  was not touched, so no re-extraction is owed.

## Tests run (CPU only, one at a time)
- `g++ -std=c++17 -Wall -Iinclude src/program/priority_reads_test.cpp` → `priority_reads_test: ok` (compiles and
  passes here; no device, clock or environment). Covers: no-high = as today; a high active gaps normal+low to half the
  chunk with the high-protected decode share; a high read never lowered/paused; a high arrival pauses a normal and a
  low read; the chunk-scale clamp and the decode-share clamp to [0,4]; the low min-share floor when the gap scale
  squeezes harder than it, its one-token minimum, its off switch, and that a normal read ignores the floor.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads` → **24 tests OK**. Suffix parse (each level,
  case-insensitive, `:latest`/unknown left alone), request rewrite + idempotency, the precedence body > header >
  model-id > key > config with the ceiling capping a model-id high, and the per-priority metric helpers + `_note_prio`.
- Sanity that the header-include build path is intact: `fast_lane_test` still `all passed`.
- `import serve.server` / `py_compile` clean.
- **Not run here**: `serve/test_priority.py` (the canonical R122 suite) — an attempt was cut short by this session's
  host move; it is the recommended CPU regression check for the `check_request` / routing / `done:` edits.

## Left for the manager (GPU / card box — built here by construction, not run)
No HIP/CUDA toolchain or build dir exists in this worktree, so the engine could not be compiled or run; GPU tests are
the manager's, listed unchanged:
1. **Build HIP + sm_61** (and the normal sm_75 box) and run the CMake suite — `priority_reads_test` now rides with the
   other header-only CPU tests; confirm the engine links.
2. **Call `priority_reads::decide()` in the live read loop** — the one real behaviour change. The decision is written
   and CPU-tested; the call site is not wired here because it lives in the 26 913-line `src/program/generate.cpp`
   (read-piece selection + the `piped_decode_budget_ms` / `SAGUARO_BATCH_DECODE_SHARE` use near `generate.cpp:11806`)
   which cannot be edited blind. Apply `Out.chunk` to the piece, `Out.decode_share_scale` to the slots' decode budget,
   and `Out.pause` to the existing slot-keepread cut.
3. **Plumb the per-request queue level into the batch protocol** (BGEN) so the engine knows each read's level — there
   is no priority field on BGEN today; this is a C++/Python protocol change. `serve` already resolves the level
   (`request_priority`).
4. **Tag the engine's own read/wait log lines** (`… prompt tokens (R reused) read in N ms after N ms queued`) with
   `prio=<name>` so `ref/tally.py` splits *read time* and *waits* by priority (the server-side `done: … prio=` covers
   written tok/s and, via `by_priority`, read tok/s).
5. Read the three `SAGUARO_PRIORITY_*` env names into a `Cfg` at the call site (only referenced in the header docs now).

## Open questions
1. Engine-side wiring (items 2-4 above): should step 2's behaviour ship gated but un-wired (this state), or wait for
   the live-loop + BGEN change in a follow-up that can be built and run on a card?
2. `done:` line now ends in `prio=<name>`. `ref/tally.py`'s `done:` regex is a `search` so it still matches, but any
   parser that anchors the end of that line needs updating — please confirm nothing downstream does.
3. `GET /metrics` `totals` gained a `by_priority` key. The web dashboard reads named keys (not an exhaustive set), so
   it should be inert, but `test_dashboard` was not run here — recommend a pass.
4. The three read knobs default 0.5 / 1.0 / 0.25; are those the values the owner wants for the 8-agent run, or tune on
   the box?
5. `serve/test_priority.py` regression run (CPU) was interrupted here — please complete it.
6. The 8-agent tally split needs items 2-4 on the card box before the priority numbers mean anything end to end; until
   then `by_priority` reports only what the server can see (written tok/s, read tok/s from the server's read clock,
   queue waits).
