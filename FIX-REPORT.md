# FIX-REPORT — P4 review fixes (`REVIEW-RESULT.md` against `PLAN-p4-priority-reads.md`)

Branch `saguaro/q1-p4-priority-reads`; review range `3191ad330..b6f69323f`. One commit per finding-group, this
report last. No GPU touched (no engine, no device test binaries, nothing that loads a card); CPU builds and
CPU-only tests only; every path stayed inside the worktree; the generated `serve/qfn_engine.py` was not hand-edited
and owes nothing (its generator source `engines/qfn/serve/server.py` is still untouched — nothing here required a
re-extraction).

## FIX-FIRST findings

### F1 (MEDIUM — `wait_ms` did not measure the queue wait) — FIXED, `a5de475ca`
`serve/server.py`: new pure helper `queue_wait_ms(stat)` (next to the `prio_*` helpers) books
**`stat.started − stat.queued_at`** — FIFO entry (`queued_at`, `serve/server.py:7107`) to the engine take
(`started`, stamped where the request left the queue, `serve/server.py:7153`); the done hook now calls
`_p_wait = queue_wait_ms(stat)` where the old `(stat.engine_t0 - my_started)` delta measured
take-to-read-start (~0 ms on QFN, `None` without the read-start hook, growing with a resumed read's pauses —
and `my_started` itself is overwritten at the take, `serve/server.py:7168`). The per-priority waits the owner's
8-agent split needs now land in `by_priority`/`wait_ms_mean`; the comment above the booking is now true as
written. 3 unit tests (`QueueWait`): entry-to-take booked; an `engine_t0` re-based 40 s out does not
move the number; no take (or a non-positive span) books no wait.

### F2 (HIGH — the flag changed no read scheduling; the plan's headline un-wired) — DOCUMENTED, owner's call, `162de9fd2`
Not wired here, deliberately: the review's own judgement is that blind wiring into the 26 913-line
`generate.cpp` (plus BGEN level plumbing) with no GPU to build or run it would be worse than the honest
deferral, and this task's brief says No GPUs. What was fixable — the shipped docs promised the un-wired half —
is fixed: `priority_reads_on`'s docstring now states that `decide()` has no caller outside its CPU test until
the card-box follow-up lands the live-loop call site, that today the flag arms only the per-priority INFO
tally line, and that merging the gated-but-un-wired state is the owner's explicit call (report open Q1); the
CHANGELOG step-2 bullet says the same instead of "off it is never called". **Owner decision outstanding:**
ship gated-but-un-wired, or hold for the wired follow-up (manager items 2-5).

### F3 (LOW-MEDIUM — three always-on behaviours vs "OFF = unchanged") — UNCHANGED, owner sign-off outstanding
Not a cheap mechanical fix: it is a scope decision the review explicitly hands the owner ("explicit owner
sign-off … or gate the suffix on `priority_reads_on()` and keep the metrics always-on, whichever the owner
intends"). Gating either way would change behaviour the report deliberately chose for tonight's A/B (the OFF
baseline reads the level and the tallies), so nothing was gated unilaterally. The three deviations stand as
documented (report line 21, open Q2): model-id suffix parse, the `done:` `prio=` tag (all in-repo parsers are
unanchored searches; external end-anchored ones would break), and the additive `totals.by_priority`. For the
night's run the flag will be ON anyway, where all three are exactly the intended behaviour.

### F4 (LOW — header edges for the future call site) — FIXED, `424c7f61e`
`engines/qfn/include/strata/program/priority_reads.hpp`: `decide()` now floors a gap read at **1 token**
whenever `full_chunk > 0` (a normal read with `0 < gap_chunk_scale × full_chunk < 0.5`, or a low read with the
min-share off, used to get `chunk == 0` and would stall a naive call site; nothing-to-read stays nothing), and
`low_floor()` caps at the full chunk and returns 0 when there is nothing to read (`low_min_share > 1` was a
floor *above* a full read; `full_chunk 0` got a one-token floor out of nothing). `Out.chunk`'s and the knobs'
docs now state the guarantees. Six new expects in `priority_reads_test.cpp` pin every edge; `g++ -std=c++17
-Wall` build clean, `priority_reads_test: ok`.

## F5 (NITS)

1. **Docstring cited the wrong header** — FIXED with F2 (`162de9fd2`): `batch_read.hpp::priority_reads` →
   `include/strata/program/priority_reads.hpp::decide` in `priority_reads_on`.
2. **No test covered the HTTP wiring** — FIXED. `serve/test_priority_reads.py` gains `MetricsSnapshot` (the
   `/metrics` `totals.by_priority` snapshot through `Service.metrics()`, landed with F1 in `a5de475ca`) and
   `HttpWiring` (a real socket on port 0: a POST with model `m:HIGH` is stripped before load-by-name, answers
   from the loaded model, its `done:` line carries `prio=high`, and the high bucket books the request and its
   queue wait — handler strip + `done:` tag + metrics tallies in one end-to-end test).
3. **`":high"` as a whole model id** — no change needed: the `("", level)` behaviour is exactly like body
   `priority:"high"` and is already spelled out in `model_priority_suffix`'s docstring ("worth a note only").

## Tests run here (CPU only, one at a time) — all pass
1. `g++ -std=c++17 -Wall -Iinclude src/program/priority_reads_test.cpp -o ../../scratch/priority_reads_test`
   (from `engines/qfn/`) → `priority_reads_test: ok` (clean build, binary in `scratch/`).
2. `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads` → **29 tests, OK** (24 + 5 new).
3. `py_compile serve/server.py serve/test_priority_reads.py` + `import serve.server` → clean.

## Left for the manager (GPU / card box — nothing below was run here)
- The report's GPU list stands unchanged: HIP + sm_61 (and sm_75) build and the CMake suite incl.
  `priority_reads_test`; the live-loop call site in `generate.cpp`; BGEN level plumbing; `prio=` on the
  engine's read/wait lines; the three `SAGUARO_PRIORITY_*` env names into a `Cfg`.
- `serve/test_dashboard` (open Q3) — not a plan-named module, not run here.
- Recommended CPU re-run on the box (not plan-named, so not run here): `serve/test_priority` (the 101-test
  R122 suite) over the touched done hook — the reviewer's 101-OK predates the F1 booking change, which the new
  HTTP test covers but the big suite exercises far more broadly.
- Owner decisions stay open: F2 (merge gated-but-un-wired vs hold for the wired follow-up) and F3 (gate scope
  for the model-id suffix / `done:` tag / `by_priority`).
