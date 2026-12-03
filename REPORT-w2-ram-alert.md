# W2 report - the web page's "RAM is nearly full" alert uses the engine's own rule (Saguaro 1.2.9-dev, serve/web + engines/qfn)

Commits (this branch, on top of `f717dd2a1` = dev):

- `027962910` step 1: the engine says its own RAM share - `INFO park_pinned_mib= / park_credit_mib=` from the park
  tick (`engines/qfn/src/program/generate.cpp`), the same INFO fold added to QFN's own pump
  (`engines/qfn/serve/server.py`), and `serve/qfn_engine.py` re-extracted
- `3f5d97e54` step 2: `memoryPressure()` follows the engine's verdict and names what is using RAM
  (`serve/web/monitor.js`), with the mortar-number page test in `serve/test_dashboard.py`
- `adbaa3679` step 3: the `/metrics` field tested (`serve/test_park_budget.py`, `ParkRamFacts`)
- (this commit) the report

**No GPU was touched**: nothing CUDA/HIP was built or run, no engine was started, no `nvidia-smi`.
`engines/qfn/src/program/generate.cpp` cannot be compiled in this worktree at all (its headers want
`<cuda_runtime.h>`, which lives outside the worktree - the manager's `ctest` build owns its syntax), so the C++
change is reviewed-by-eye only; the Python driver change is `py_compile`-clean and the extraction was re-run and
verified. The two test modules the plan names were run alone, `TMPDIR` under `scratch/` (table below).

## 1. The bug as filed (Ken 12-02, mortar)

The Monitor page compared the raw hardware reading with the park floor: `memoryPressure()`
(`serve/web/monitor.js`) warned when `ram_total - ram_used < engine.park_free_mib`. On mortar (91 GB, QFN UD-Q4
resident) that is 10.5 GB free under the 11.5 GB floor - always - because ~80 GB of the "used" is the engine's own
pinned expert tier and K/V pool. The engine's own rule (`pressure_need`,
`engines/qfn/include/strata/core/park_policy.hpp`) credits exactly those bytes back (`Memory::own_pinned`, P124a,
written for this box), so the engine saw no pressure and parked nothing, while the page cried wolf and blamed
"other programs" for the engine's own ~81 GB.

## 2. What the page got: the engine's credit, exported (the cheapest honest source)

The plan asked to "find the cheapest honest source: the engine already computes `Memory.own_pinned` for
park_policy". It does, every park tick (`generate.cpp` `park_tick`: `mem.own_pinned = pinned arena | live tier
+ qsa_kv_host_bytes()`), together with the terms the page cannot read for itself - PSI, swap level and the swap
MOVEMENT (P124x/P125y c3). The page has a MemAvailable reading (the server's psutil sampler) but NO swap reading,
and the plan's rule says "no credit while swap is high / severe, as the engine does" - so the page must not
re-derive the credit; it must be told. Two options were weighed:

* compose the share from fields that already ride `/metrics` (`arena_mib` / `tiers.now.ram_gb` /
  `context.pinned`) - rejected: the STAT and HMEM lines that carry them are generation-time and go stale while
  idle, none of them says whether the credit STANDS right now (severe / swap_high), and the rounding (0.1 GB) is
  the page's own units, not the engine's;
* **said from the engine, where the rule is judged** - taken.

The engine's park tick now emits, on every change of the pair:

```
INFO park_pinned_mib=<own_pinned MiB> park_credit_mib=<what the engine credits right now>
```

`park_credit_mib` is `own_pinned` while the credit stands and `0` when `severe` or `swap_high` voids it
(`park_policy.hpp`), i.e. exactly the rule `pressure_need` applies on the same `Memory` sample. INFO because the
server already folds a mid-serve INFO into the engine's facts (`serve/server.py`'s `_VlenLines`, the `vision_lend=1`
path) and `/metrics`' `engine` section IS those facts - no server-side parser change was needed for the shared
server (the mortar path). Only a changed pair reaches the pipe: a calm box says the pair once, a give-back storm
at most once per tick (the same channel and cadence the `INFO sess_event=dropped` lines already use).

## 3. The engine change (`engines/qfn/src/program/generate.cpp`, `027962910`)

`park_tick` (the serve thread's once-a-second tick, run idle and between windows while the conversation cache is
on):

* the memory sampling - `sample_host_memory`, `own_pinned` (arena | live tier + live K/V pool), PSI, swap level
  and movement - and the new INFO pair (`:19902-19955`) moved ABOVE the `conversations.size() == 0 && pooled == 0
  && !tier_movable` early return (`:19958`). That shape - resident arena, nothing parked this second - is mortar's
  own page at rest, and it is exactly when the page needs the share; P125y already ran the tick before this return
  whenever the tier could move, so the sampling itself is not new, only its reach.
* the pair is said only when it changed (`park_pin_said / park_cred_said`, `:19882-19884`).
* the releases, give-way and plan logic below the moved return are untouched: when the tick has nothing to give,
  it returns right after the pair, as before.
* one honest behaviour note: the swap-movement bookkeeping (`park_swpio_prev`) now advances on every tick
  instead of freezing while nothing is parked, so the first `swap_recent` after the parks appear covers one tick,
  not the gap - which is what P125y c3's rule always meant to read.

`park_policy.hpp` itself did not change; `park_credit` is computed at the call site from its exported
`severe` / `swap_high`, the same two predicates `pressure_need` uses.

## 4. The driver change (`engines/qfn/serve/server.py` + re-extraction, `027962910`)

QFN's standalone pump let an INFO line after READY fall through into a request's line stream (only session-note
INFOs were consumed) - the shared server's `_VlenLines` is what consumes them on the mortar path. The pump now
folds a mid-serve INFO into `self.info` itself, key by key, exactly as `_VlenLines` does (`server.py:1438-1446`),
so the new pair lands in the standalone server's engine facts too and no INFO can reach a token stream.
`serve/qfn_engine.py` was NOT edited by hand: `tools/saguaro/extract_qfn_engine.py` was run (153 definitions) and
the pump hook is the only difference it wrote.

## 5. The page change (`serve/web/monitor.js:719-760`, `3f5d97e54`)

`memoryPressure()` now warns only under the engine's verdict:

* `free + engine.park_credit_mib >= engine.park_free_mib` (floor) -> silence. Mortar (91 total / 81 used / 80 own,
  credit on) keeps quiet; the engine parks nothing there and neither does the page complain.
* when it fires, the line says what is using RAM: the engine's own share and the other programs' bytes
  (`used - pinned`), and "Close other programs" rides along only when the other programs hold at least the
  shortfall - on the swap-style page where the engine itself is the 80 GB, the line says so instead of advising
  to close programs that hold 1 GB.
* an engine that does not report its share (`park_pinned_mib` absent: older builds; the other engines) gets no
  low-RAM line at all - the plan's "no line when they cannot report their own share". Behaviour for the maya
  engines is unchanged either way: they print neither `park_free_mib` nor `park_budget`, so the line never fired
  for them before (grep: no `park_free_mib` source outside `generate.cpp` in this repo).
* the over-budget parked line is kept verbatim, same budget gate (round-2 finding 3 intact: floor printed with
  `--conversation-cache-mib 0`, budget 0, silence).
* the stale comment claiming `/metrics` carries no swap reading "noted in the report" is replaced with what is
  true now: the engine's credit is the page's source for the no-credit case.

## Files changed

| file | what |
|---|---|
| `engines/qfn/src/program/generate.cpp` | `park_tick`: memory sampling + share said before the nothing-parked return; `INFO park_pinned_mib / park_credit_mib` on change |
| `engines/qfn/serve/server.py` | the pump folds a mid-serve INFO into the engine's facts (never into a request) |
| `serve/qfn_engine.py` | re-extracted from the above (generated, not hand-edited) |
| `serve/web/monitor.js` | `memoryPressure()` on the engine's credit, cause-naming wording, no-share silence |
| `serve/test_dashboard.py` | `test_memory_pressure_gets_a_banner` -> `test_memory_pressure_line_uses_the_engines_own_rule` |
| `serve/test_park_budget.py` | `ParkRamFacts`: the INFO fold, `/metrics` engine section, the no-share case |

## Tests run (CPU only, one module at a time, `TMPDIR=./scratch/tmp`, venv python, node v20.19.2)

| module | result |
|---|---|
| `serve/test_dashboard.py` | 102 tests, OK (58.1 s) - includes the rewritten page-logic test |
| `serve/test_park_budget.py` | 12 tests, OK (0.6 s) - includes the three new `ParkRamFacts` tests |

The page test pins the plan's numbers: mortar (91 GB total, 81 used, 80 own) -> NO warning; the same engine with
other programs at 20 GB and the credit stopped -> the warning, naming them (`other programs hold 21.0 GB of the
101.0 GB in use ... Close other programs`); the engine-heavy swap page -> the warning WITHOUT the close-programs
advice (`This engine's own resident model and cache hold 80.0 GB ... closing them cannot lift RAM back over the
floor`); the mangonel fixture without share fields, and a budget-0 page -> silence; both banners still land on
Banners, and the parked-over-budget line is unchanged. The real mangonel fixture stays warning-free.

## Manager's card-test list (CPU-only here, so these are unverified on hardware)

1. `ctest` in `engines/qfn` first: nothing in this worktree can compile `generate.cpp` (CUDA headers), so the C++
   edit's syntax, the `UINT64_MAX` sentinel and the moved early return are the manager's build's first check.
2. Mortar itself, QFN UD-Q4 resident: the Monitor page must NOT show "RAM is nearly full" while free RAM sits under
   the floor and the engine is calm (the 12-02 incident, before/after).
3. `GET /metrics`: `engine.park_pinned_mib` / `engine.park_credit_mib` present within a second of READY, and on a
   movable-tier box (`--resident-budget-gib`) `park_credit_mib` follows `tiers.now.ram_gb` through give-back and
   take-back rounds; with `--conversation-cache-mib 0` neither field is said and no RAM line appears.
4. A real pressure page: drive the free RAM under `--conversation-cache-min-free-mib` with another program (credit
   stops: `park_credit_mib=0`) and confirm the banner fires and names the other programs; a swap storm (level over
   `SAGUARO_PARK_SWAP_MIB` and moving) is the second trigger.
5. While a give-back storm runs, a long request answers unchanged - the new pump hook consumes the INFO pair and
   nothing lands in a token stream (also the `serve/test_server.py` / `engines/qfn/serve/test_*` CPU modules, which
   the plan did not name and were not run here, belong to the merge-time CPU table).
6. The park release paths (park_pressure / park_budget card tests) with the tick re-ordered: releases fire exactly
   as before - the plan/give-way code below the moved return is untouched, and `park_policy_test.cpp` passes by
   construction (the header did not change).

## Open questions

1. The plan's scenario "same with 20 GB used by other programs -> the warning, naming them" cannot sit on a 91 GB
   total (80 own + 20 other > 91). It is taken as "same engine and floor, the host big enough for both": the test
   page is 102 GB total, 101 used, and it warns because the free RAM sits under the hard floor and the engine stops
   crediting - the engine's own severe cutoff is what makes "the other programs are the cause" true. Taken
   literally with the credit ON, no such page can ever warn (own is credited, 10+80 >= 11.5) - which is the point
   of the fix, so the severe reading is the only one that matches "naming them".
2. The page's `free` is the server's psutil MemAvailable (global), while the engine's `severe` / releases judge
   its own `sample_host_memory` (cgroup-aware). They agree on a bare host; inside a cgroup the banner's number can
   read friendlier than the engine's. If that matters, the engine could also export its `available` and the line
   would quote the engine's reading end to end.
3. `park_credit_mib` is only said while the conversation cache is enabled (the tick's own gate). An engine with
   parking off prints no share - harmless today, because with `budget_bytes 0` the page keeps both lines silent
   anyway, but it does mean "cache off + other programs genuinely eating the host" shows nothing.
4. A skipped tick (mid-release `park_busy`) can leave the pair stale by ~1 s on a give-back storm; the page's
   staleness gate is 30 s for the tier card and none for this line. Accepted as noise-scale.
5. No CHANGELOG entry was added (the 1.2.9 section is still the empty cut-time draft and the plan did not name
   it); the merge into `saguaro/dev` is the natural place for the bullet.
6. `tools/saguaro_top` reads `park_free_mib` from the same metrics fixture but has no pressure line of its own
   (checked) - if one is ever added, it should read this pair the same way.
