# REVIEW-RESULT — P4 step 1 (priority-aware prompt reads), `git diff 3191ad330..HEAD`

**MERGE-WITH-NITS**

This is a re-review of the HEAD *after* the first review round's fixes (F1/F4/F5 landed, F2/F3 documented as
owner calls). The code that ships is correct and safe: every plan-named CPU test compiles and passes here, the R122
regression suite passes over the touched done hook, locks/threads/stdout are clean, the generated-file rule was
respected, and no secrets/external paths. The two things standing between this and a clean MERGE are *decisions*,
not code bugs: the plan's headline behaviour is shipped un-wired (F2), and the OFF path is not actually unchanged
(F3/G). Merging this PR breaks nothing; it just does not yet deliver the headline value, and the owner must sign off
on that explicitly. Remaining fixable items are small (nits).

## Findings by severity

### F2 (HIGH — plan completeness, documented, owner's call): the flag changes no read scheduling
The plan's core build item (2) — "while any high request is decoding or reading, a lower-priority prompt read runs
only in gaps…" (PLAN lines 9-11) and item (3) (min share) — are the **pure decision unit only**.
`priority_reads::decide()` (`engines/qfn/include/strata/program/priority_reads.hpp:61`) and `low_floor()` (:52)
have **no call site in any shipped engine source** — grep over `engines/qfn/src` (non-test) and `engines/qfn/serve`
returns only `src/program/priority_reads_test.cpp` (`:5,:9,:128`). BGEN carries no per-request level; the engine's
read-log lines are untagged. So `SAGUARO_PRIORITY_READS=1` changes exactly one observable today: the throttled
tally line (`serve/server.py:7691-7692`) plus the `/metrics` buckets. On **or off**, every prompt read schedules
byte-identically to base. This is honestly stated (`priority_reads_on` docstring `serve/server.py:463-478`;
CHANGELOG step-2 bullet), and blind wiring into the 26 913-line `generate.cpp` with no GPU here is worse than the
honest deferral — but it must be the owner's explicit decision, not a silent merge. Until the card-box call site
(READ + BGEN level + tagged engine log lines) lands, the `prio=`/`by_priority` split measures scheduling that is not
yet priority-aware. The decision unit itself is correct and CPU-tested, so this is a merge-scope decision, not a bug.

### F3 (MEDIUM — brief invariant "OFF = byte-identical", documented, owner's call): three always-on behaviours
The brief is categorical: "behaviour with the feature OFF must be unchanged (byte-identical paths)". With the flag
**unset**, base→HEAD still differs in three ways, none gated by `priority_reads_on()`:
- **model-id suffix parsed + applied unconditionally** (`model_priority_suffix` `serve/server.py:402`, called at
  `:9477` and `:3926`): a model id ending `:high|:normal|:low` is stripped and **raises the queue level**, and the
  stripped bare name then feeds `_load_by_name` (`:8755`), so an id that previously matched nothing (and answered
  from the loaded model) can now match a *different installed model and start a model switch**, or run at `high`
  where it ran at `normal`. Requires a live model id ending in those tags — quant tags (`:Q4_K_M`) and `:latest`
  (`:402-410`) are spared, but `foo:low`/`foo:high` are real ids in some registries.
- every `done:` line gains ` prio=<level>` (`serve/server.py:7690`) — all **in-repo** parsers are unanchored
  searches and keep matching (`ref/tally.py`, `tools/saguaro/check_monitor.py`, `tools/setup_tui.py`), but an
  external end-anchored parser breaks (REPORT open Q2).
- `GET /metrics` `totals` gains `by_priority` (`serve/server.py:5780`), under `status_lock` — additive and inert for
  the named-key dashboard, but still an OFF-path change.
Defensible for the A/B (the OFF baseline run wants the level and the tallies), and the report scopes the gate to
steps 2-4 (`REPORT:21`) — but the brief states the invariant categorically, so this needs an **explicit owner
sign-off**, or gate the suffix on `priority_reads_on()` (keeping the metrics always-on) whichever the owner intends.

### G (MEDIUM — code vs plan/CHANGELOG): step 1 is labelled gated but is not
The plan gates the whole build with "Behind SAGUARO_PRIORITY_READS=1, default OFF" (PLAN line 13, written after
items (1)-(4)), and the CHANGELOG's first bullet labels step 1 "(P4 step 1, `SAGUARO_PRIORITY_READS=1`, default
off)". But `apply_model_priority` runs **ungated** (`serve/server.py:9477,3926`), so step 1 (the model-id `high`) is
not behind the flag. Either implement the gate (see F3) or correct the plan/CHANGELOG wording — as written, the docs
assert a gate the code does not implement. (Same root as F3; flagged separately because it is a doc-vs-code
mismatch the fixer should reconcile, not only a gate-scope choice.)

## Nits (LOW — fix before the night's numbers are trusted, none are merge-blockers)
- **N1 (level used by the bucket):** the per-priority tally books the **request's** resolved level via
  `request_priority(sampling)` (`serve/server.py:7671,7688`) = `req["_priority"]`, which is set in `check_request`
  *before* the conversation's own priority can override the scheduling level (`serve/server.py:7117-7120`,
  `stat.fifo_prio = prio`). For a Monitor conversation-priority request the bucket and the level the scheduler (and
  the future BGEN wiring) will actually see diverge. The agent / model-id path the 8-agent test uses is unaffected
  (no conv override), so this is cosmetic today — but `stat.fifo_prio` is the level that should drive the split once
  the engine is wired.
- **N2 (read-tok/s methodology):** the bucket's `read_ms` uses the engine's own read clock `eng_read[1]` when present
  (`serve/server.py:7668`), which the top-line path deliberately caps with `wall_pf` at `serve/server.py:7622-7627`
  because an engine's own read rate can be 2-3x the real one. `prio_rate`'s `read_tok_s` therefore can run ahead of
  `totals`' read rate for engines that report a read clock. Internally consistent (sums over sums), but not directly
  comparable to the headline read rate — cap it the way `pf_s` is, or note the difference.
- **N3 (cosmetic):** `prio_rate` returns `wait_ms_mean = round(x, 0)` → a float (`120.0`) in `/metrics`, and
  `prio_log`'s truthiness test (`if r['wait_ms_mean']`) hides a genuine 0 ms mean. Harmless.

## Re-verified FIXED since the prior round (F1/F4/F5)
- **F1 (queue wait):** `queue_wait_ms` (`serve/server.py:510-518`) books `stat.started − stat.queued_at` — the
  entry→take span: `stat.queued_at` = function-entry `my_started` (`:7099,:7107`), `stat.started` = the engine take
  (`:7149/:7153`); `engine_t0` (read-leg, re-based) is not used. `_note_prio` receives it at `:7669`. Pinned by the
  3 `QueueWait` tests and asserted end-to-end (`waits==1`) in `HttpWiring`. Correct.
- **F4 (header edges):** a gap chunk is floored at 1 token whenever `full_chunk > 0` (`priority_reads.hpp:74`),
  `low_floor` caps at the full chunk and returns 0 on nothing-to-read (`:52-57`); six new expects
  (`priority_reads_test.cpp:115-126`) pin each edge. Clean `-Wall` build, test ok.
- **F5 (nits):** docstring header citation corrected to `include/strata/program/priority_reads.hpp::decide`
  (`serve/server.py:463-468`); HTTP wiring now covered — `MetricsSnapshot` (the `/metrics` `by_priority` snapshot)
  and `HttpWiring` (a port-0 socket: `m:HIGH` stripped before load-by-name, `done:` carries `prio=high`, high bucket
  books the request and its queue wait).

## Verified clean
- **Generated-file rule:** the range touches neither `serve/qfn_engine.py` nor its generator source
  `engines/qfn/serve/server.py` (`git log 3191ad33..HEAD --` both = empty); generator confirmed at
  `tools/saguaro/extract_qfn_engine.py:10` (`OUT`) / source reference at `:2-4`. No hand edit, nothing owed.
- **Locks/threads/stdout:** `status_lock` is a non-reentrant `threading.Lock` (`serve/server.py:3811`). The writer
  (`_note_prio` via the done hook) runs under `with self.status_lock` opening at `:7591`; the reader (`by_priority`)
  under `:5772`; `_prio_log_t` is initialised at `:3793` and read/written only inside that same `:7691-7693` block.
  The new code never acquires `status_lock` while already holding it (no nested acquire introduced). The two prints
  (`done:` `:7690`, tally `:7692`) are each a single `print(..., flush=True)` line, in the same lock scope as the
  neighbouring old lines → stdout interleaving is unchanged. `prio_*` helpers take no locks.
- **Precedence/ceiling:** body > header > model-id > key > config, then the key `max_priority` caps
  (`serve/server.py:3926-3941`); `is not None` guards keep level `0` (low) from falsy bugs; `apply_model_priority`
  is idempotent and rewrites `req["model"]` before `_load_by_name` (`:9477`) and defensively in `check_request`
  (`:3926`); `with_shared` (`:4075-4080`) preserves `_priority_model` (`dict(req)` copy). Tested.
- **Header purity / CMake:** `priority_reads.hpp` is header-only, no GPU/clock/env; the CMake registration
  (`engines/qfn/CMakeLists.txt:1787-1791`) copies the `fast_lane_test` idiom and builds nothing but a test.
- **Hygiene:** commits are one-per-step (+ report/review/fix-report); no `Co-Authored-By` / `Claude-Session` /
  `Assisted-by` trailers (checked over the whole range); diff touches only the report's named files; no secrets; no
  repo-external paths in code (the only `/opt/llm/saguaro/.venv/bin/python` strings are the documented interpreter
  path in docs/test docstrings).

## Tests run here (CPU only, one at a time) — all pass
1. `g++ -std=c++17 -Wall -Iinclude src/program/priority_reads_test.cpp` (from `engines/qfn/`) →
   `priority_reads_test: ok` — clean `-Wall` build, binary in `scratch/`.
2. `g++ … src/program/fast_lane_test.cpp` → `all passed` (header-include build path intact).
3. `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads` → **29 tests, OK** (includes the new
   `QueueWait`, `MetricsSnapshot`, `HttpWiring`).
4. `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority` (R122) → **101 tests, OK in ~126 s**; its
   output shows the new unanchored `done: … prio=normal` format — this closes the FIX-REPORT's recommended re-run of
   the big suite over the touched done hook (the F1 booking change).
5. `py_compile serve/server.py serve/test_priority_reads.py` + `import serve.server` → clean.

## Left for the manager (GPU / owner)
- **Owner decisions (the only real blockers to a clean merge):** F2 (merge gated-but-un-wired vs hold for the wired
  follow-up), and F3/G (gate scope for the model-id suffix / `done:` tag / `by_priority` so OFF truly equals base,
  or keep the additive OFF behaviour and correct the plan/CHANGELOG wording).
- The REPORT's GPU list stands unchanged: HIP + sm_61 (and sm_75) build and the CMake suite incl. `priority_reads_test`;
  the live-loop call site in `generate.cpp` (apply `Out.chunk`/`Out.decode_share_scale`/`Out.pause`); BGEN per-request
  level plumbing; `prio=` on the engine's read/wait lines; read the three `SAGUARO_PRIORITY_*` env names into a `Cfg`.
- `serve/test_dashboard` (REPORT open Q3) — not run (not a plan-named module); the additive `by_priority` key looks
  inert (no JS reference), confirm on the box.
- Reconfirm downstream `done:` parsers stay unanchored (the repo ones do; REPORT open Q2 is about external ones).
