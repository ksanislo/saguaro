VERDICT: FIX-FIRST

# REVIEW-RESULT - priority-range-145 (one priority scale, 0 to 9)

Reviewed `git diff cf5062ba9993e8937768a7fc5b0c71b77a78c6e4..HEAD` (17 files, all `.py`/`.md`/`.toml`; **no C++/HIP/CUDA/Metal file changed**) against `PLAN-priority-range-145.md` and the manager-rewritten `REPORT-priority-range-145.md`. Re-executed CPU-only here (no GPU of any kind, nothing started). All seven plan-named test modules pass: **201 tests OK** (`test_priority_scale` 11, `test_priority` 103, `test_priority_reads` + `test_priority_engine_cut` 40, `test_rank_server` + `test_rank_http` + `test_rank_serve` 47).

Three required items are missing or broken, so this is **FIX-FIRST**, not MERGE. No HIP syntax check and no CUDA target build is owed (nothing native changed); the GPU on-card priority/read cuts and the token-for-token resume stay with the manager (`REPORT:23`).

---

## Findings

### F1 - HIGH - the shared host gets `fair_slice_s` 0; the plan names it a default-60 engine
`serve/server.py:1113-1127 fair_slice_seconds` computes
`keeps = getattr(engine, "can_pause", False) or getattr(engine, "keeps_stopped_batch_read", False)` and returns `FAIR_SLICE_S` only when `several > 1 and keeps`, else `0.0`.
The shared host `ModelHostEngine` (`serve/model_host.py:297-304`) sets `keeps_stopped_read = True` (its own docstring: "a stopped request's conversation stays at the token it reached: the next goes on there") and `multi` from info (can be >1, `serve/model_host.py:389`), but has **neither** `can_pause` **nor** `keeps_stopped_batch_read`, so `keeps` is False and the shared host's default turn length is **0**.
PLAN line 18 is explicit: "make it the config key `fair_slice_s`, default 60 **ONLY where the engine keeps a paused chat's state in memory (the shared host, qfn batch)**, else 0 as today." The shared host keeps a paused chat's state in memory and is named as a 60-engine; it gets 0. This also contradicts `REPORT:43` ("60 if paused chats stay in memory"), `CHANGELOG.md:25-26`, and `docs/SETTINGS.md:3014`.
The qfn batch path is correct (slot-admit sets `keeps_stopped_batch_read`, so `keeps` is True -> 60); only the shared host is wrong. `serve/test_priority_scale.py:177-192 test_the_turn_s_length` uses `SimpleNamespace(multi=4, can_pause=...)`, so it encodes the same `can_pause`-only assumption and does **not** catch this.
**Fix:** add `keeps_stopped_read` to the `keeps` set (one attribute), e.g. `... or getattr(engine, "keeps_stopped_read", False)`. No other engine is affected: `StrataEngine` (`serve/server.py:2131`), ik2 fallback (`:2189`), hy4 fallback (`:2209`) and solo QFN (multi=1) keep their current values.

### F2 - HIGH - `release()` leaks `_yields`, permanently starving waiters
`_yields` is incremented on a claim (`step_aside` `serve/server.py:899`, `claim_yield` `:797`) and decremented only at `unclaim_yield` (`:803`) and `yield_place` (`:924`). `release()` (`:970-994`) discards `_claimed` (`:984`) and pops `_rest` (`:985`) but **never decrements `_yields`**.
Leak path (the exact race `REPORT:44-45` asks to review): a cut answer claims a place, then the token-loop `finally` (`:7928-7931`) **retains** the claim because `not (cut and not closed and act is None)` is False; the tail-drain then yields to the client (`:7949`/`:7957`, QFN `collect_tail`/`take_spill`); a client disconnect there raises `GeneratorExit` inside the drain, which no `finally` covers, so control reaches `_turn`'s `finally` (`serve/queues.py:187-196`) -> `fifo.release(...)` with `hold[0]` still True and the claim outstanding. `_yields` is left +1 **forever**.
Effect: `need = sum(waiter units) - free - _yields` (`:789`, `:889`) is permanently 1 lower, so `need <= 0` and `step_aside`/`claim_yield` return False when they should claim -> a waiting higher-or-equal request never gets a place. Priority preemption and equal turn-taking silently die on that FIFO. No test exercises it (`test_priority_scale.Runner` claims then `yield_place`s atomically, so `tearDown`'s `(_used,_yields,_held,_claimed)==(0,0,[],set())` still passes).
**Fix:** in `release()`, if the releasing thread is in `_claimed`, decrement `_yields` (mirror `unclaim_yield`); or unclaim on the cut path before the tail-drain yields / on `GeneratorExit`.

### F3 - MEDIUM - `svc.status` carries no separate `paused` count (plan line 19)
PLAN line 19: "'queued' and 'paused' counted apart (svc.status), for GET /capacity (serve-capacity-145 shows them)." Contract `ref/CHOLLA-API.md:16`: `"queued": waiting, nothing read yet; "paused": started, waiting to go on. Neither is in slots.busy`.
`serve/server.py:4698` initialises `self.status = {"busy": False, "queued": 0}` and every write (`:8007-8008`, `:8061`, `:8293`, `:8311`, `:8959-8963`) touches only `busy`/`queued`/`started`. There is **no `paused` counter**. Worse, a started-then-cut runner is re-queued into `status["queued"]` (`:8008`, `stat.paused_for_priority` set at `:8024`), i.e. folded into "queued" although the contract defines it as "paused". The branch's own hunk only changed `stat.priority = prio_name(prio)` here.
Scope note for the manager: `/capacity` itself is serve-capacity-145's (not in this base), but the plan asks this branch to **carry the two counts in `svc.status`** so that route can show them; serve-capacity-145 deriving the split from `paused_for_priority` would still leave this branch's "queued" misclassifying started runners.

### F4 - LOW - the equal-turn path does not check the 5 s rest (plan line 18)
PLAN line 18: "the 5 s rest after a continue holds here too." `step_aside` honours `REST_S` (`:890`, `:895`), but `claim_yield`'s level path (`:784-798`) consults neither `_rest`/`REST_S`. Subsumed when `fair_slice_s >= 5` by the runner-side `time.monotonic() - t0 >= slice_s` gate (`:7912`, `t0` resets per generate call); violated only for `fair_slice_s` in (0, 5).

### F5 - LOW - engine priority map boundary: levels 1-2 are "low" to the queue but NORMAL to the engine
`serve/qfn_engine.py:3162-3167` maps 0-9 -> the engine's 3 levels as `PRIO_LOW if prio==0 else PRIO_HIGH if prio>=7 else PRIO_NORMAL`, while `prio_name()` calls 0-2 "low" (`serve/server.py`). So levels 1-2 are labelled low yet get no engine idle rule. Latent while `SAGUARO_PRIORITY_READS` is off (default, `REPORT:31-35`); `test_priority_engine_cut` pins only the C++ 0/1/2 parse, not the driver's boundaries.

### N1 - NIT - stale comments
`FairLock` `AGE_S` comment says "levels 1-8" (`serve/server.py:654`) but `_eff` ages `PRIORITY_LOW < p < 7` capped at 7, i.e. levels 1-6 (`:704`, docstring "Levels 1-6"). `check_request` comment "high / normal / low -> 8 / 5 / 2, ranks.LEGACY_RANKS" (`:4971`) and `serve/test_rank_server.py:179` are stale vs `serve/ranks.py:25 LEGACY_RANKS = {"low":0,"normal":5,"high":9}`; `LEGACY_RANKS` is now referenced only in comments (effectively dead).

### N2 - NIT - REPORT does not list the ceiling cases
PLAN item 1 says "list the cases in the report" for the ceilings; `REPORT:29-30` gives only one general sentence, no enumerated cases. The behaviour itself is correct (see Clean checks).

### N3 - NIT - test coverage gaps
No named module covers plan line 11's "two copies" scenario (no `copies`/`host_copies` reference in `test_priority*`/`test_rank*`). `test_seventeen_on_sixteen` (`serve/test_priority_scale.py:109-116`) asserts only `cuts()==[15]` (one 2 paused, the 8 runs) and not plan line 17's "the 2s then take turns by the 60 s rule" arm. Token-for-token resume and the on-card cuts are GPU work for the manager (`REPORT:23`).

### N4 - observation - derived-rank values changed for the words
`high` 8->9, `low` 2->0 (`normal` 5 unchanged). Relative order is preserved and rank sharing stays off (plan line 15), so default-config behaviour for old clients is order-identical. `rank 0` "never ages" (`serve/ranks.py:59`) now applies to `low` - intended by the unification, worth a confirm.

---

## Clean checks (verified here, not taken on the report's word)

- **Ceilings correct.** `check_request` (`serve/server.py:4917-5000`) sets `_priority = level` (capped only by the key's `max_priority`, `:4946-4949`), then `rank = level` (`:4990`) clamped by `ceiling` (key `max_rank` -> key `max_priority` -> `self.rank_ceiling`, `:4984-4995`). For `priority:"high"` with no key ceilings, `_priority` stays **9** (the FIFO/preemption value; `request_priority` `:1612` reads `_priority`, used at `:8274`) while `_rank` clamps to 5 - same shape as the old world (priority 2 unclamped, rank 8->5). "high" is not lost. Test log confirms: "[saguaro] rank 9 from the queue level, kept to the ceiling 5 (no key: the server's rank ceiling)".
- **Feature-OFF / old-client unchanged.** Engine wire scale stays 0/1/2; the 0-9->0/1/2 map (`serve/qfn_engine.py:3162-3167`) and the `prio=` tag fire only when `SAGUARO_PRIORITY_READS` is on. Old clients sending words keep relative order; rank sharing off. No byte-path regression found.
- **Constants/route.** `PRIORITY_HIGH/NORMAL/LOW = 9/5/0` (`serve/server.py:464`); `PRIORITY_RANGE = [ranks.RANK_MIN, ranks.RANK_MAX] = [0, 9]` (`:468`, `serve/ranks.py:18`) with the comment that there is no `GET /capacity` in this base - correct for serve-capacity-145.
- **Locks - no nested acquire of a non-reentrant lock.** `FairLock._cv = threading.Condition(threading.Lock())` (`serve/server.py:657`) is non-reentrant, but every method either touches fields directly under it or calls only the documented lock-free helpers (`_idle_wait`, `_fits`, `_eff`, `_first`, `_unhold`, `_units`); `acquire`'s `me = self.enqueue(...)` (`:741`) is dedented outside the `with self._cv:` block (`:731-740`). No nested acquisition.
- **Threads/stdout.** Every new/changed log line is a single `print(..., flush=True)` call - one atomic line each; no interleaving risk introduced.
- **Generated file.** `serve/qfn_engine.py:1-3` states "This file is the source: edit it directly" - it is **not** generated (no generator exists; `tools/gen_region_map.py` targets `engines/qfn/src/program/generate.cpp`). The diff's `qfn_engine.py` change is a direct, targeted edit consistent with the header; no generator was bypassed.
- **Protected tests - contract-driven, not weakened.** `test_priority.py` invalid value `5`->`10` (10 is out of 0-9) plus a new number-accepted test; `test_rank_serve.py:94-103` expected ranks `[2,4,5,8]`->`[0,4,5,9]`; `test_rank_serve.py:105-120` request A `{"rank":5,"priority":"high"}`->`{"rank":9}` and `[5,8]`->`[9,9]`, justified because "rank wins" now makes A level 5 (cuttable by a 9), so A must be 9 to stay "nothing cuts it". The tests' purpose ("a queued turn takes the new level") is preserved.
- **D-069 (no decision by card product name).** No new violation: the `CHANGELOG.md` "Tesla P40" lines are pre-existing context, not added by this branch (checked in `git diff -- CHANGELOG.md`).
- **Paths/secrets.** The diff touches only in-repo files; no absolute paths outside the repo, no secrets.

---

## Plan conformance

| Plan item | Status | Evidence |
|---|---|---|
| 1. Lock on 0-9; pausing rule; old names/keys/Monitor H-N-L + /priority route work; numbers accepted; ceilings (nobody loses "high") | done | `PRIORITY_HIGH/NORMAL/LOW=9/5/0` (`serve/server.py:464`); `priority_level` accepts 0-9 + words (`:471`); `rank=level` (`:4990`); ceilings keep `_priority`, clamp `_rank` (`:4946-5000`); `test_priority` 103 OK. Minor: REPORT omits the ceiling cases (N2). |
| 2. 5 s rest after a continue; aging moves a waiter up the line only | partial | `step_aside` honours `REST_S` + line-only aging (`serve/server.py:890,895`; `_eff :698-709`); but `claim_yield` level path has no `REST_S` check (`:792-796`) - subsumed when `fair_slice_s>=5`, violated below (F4). |
| 3. Reads: a low number's read steps aside for a higher one where "normal" does for "high" | done | read-tick `step_aside` on 0-9 (`serve/server.py:7850-7866`); `test_priority_reads` 36 OK, `test_priority_engine_cut` 4 OK. |
| 4. Every place comparing 0/1/2 found (server, families, qfn_engine, model_host, copies, dashboard, Ollama, Anthropic) | done | diff is Python only; `qfn_engine` maps 0-9->0/1/2 (`:3162-3167`); no C++ changed; families/model_host/queues carry no raw 0/1/2 comparisons (verified). Engine wire scale stays 0/1/2 - latent while `SAGUARO_PRIORITY_READS` off (F5, `REPORT:31-35`). |
| 5. `"priority_range":[0,9]` in GET /capacity, else a constant | done | no `/capacity` route in this base; `PRIORITY_RANGE=[0,9]` constant (`serve/server.py:468`) for serve-capacity-145. |
| MRS: `fair_slice_s` key, default 60 ONLY where engine keeps a paused chat in memory (shared host, qfn batch), else 0 | **missing (shared host)** | key + `fair_slice_seconds` done (`serve/server.py:1103-1127`); qfn batch 60 OK; shared host gets 0 - `keeps` omits `keeps_stopped_read` (`:1126`), contradicting plan:18, `REPORT:43`, `CHANGELOG:26`, `SETTINGS.md:3014` (F1). |
| MRS: 5 s rest holds here too | partial | see item 2 / F4. |
| MRS: never pause for an equal while a place is free | done | `claim_yield` `need<=0` when free (`serve/server.py:789-791`); `test_a_free_place_cuts_nobody` OK. |
| MRS: "queued" and "paused" counted apart (svc.status) | **missing** | `svc.status` has "queued" only (`serve/server.py:4698`); no "paused"; re-queue folds started-then-cut runners into "queued" (`:8008`) though contract:16 defines them "paused" (F3). |
| MRS test: 16@2 + one 8 -> one 2 paused, 8 runs; the 2s take turns by the 60 s rule; token-for-token | partial | `test_seventeen_on_sixteen` checks pause+run only (`serve/test_priority_scale.py:109-116`); take-turns arm + token-for-token not asserted (N3); token-for-token/on-card -> manager GPU. |
| Tests: 2v5v9 1 place / 4 places / two copies; equals; only-as-many; rest; nobody starves; token-for-token; old names unchanged (all test_priority*/test_rank* pass, not weakened) | partial (mostly done) | 201 tests pass across 7 named modules; "two copies" in no named module; token-for-token -> GPU; protected-test edits contract-driven, not weakened (N3). |
| docs/SETTINGS.md + USING.md one text for both; CHANGELOG 2 lines; REPORT <=50 lines | done | `docs/SETTINGS.md:381,3014`; `docs/USING.md:27,38,41`; CHANGELOG 2 bullets (`:22-26`); REPORT 45 lines. |

Rules checked: none touched - `plans/arch-next/SPEC-saguaro.md` is absent from this worktree (no `plans/` directory), so there are no SPEC rule ids to check; `ref/RULES.md` (1.4.1, the 12-28 addition, and D-069 "no decision by card product name") and the review brief were checked instead - no D-069 violation introduced.

## For the manager

- GPU on-card priority/read cuts and the token-for-token resume are left to you (`REPORT:23`); I ran nothing that touches a GPU.
- Push is your job; I only wrote and committed `REVIEW-RESULT.md`.
- `REVIEW-RESULT.md` is committed with a named-path `git add -f` past the shared exclude that names it (`/data/llm/maya/.git/info/exclude:1841`) - the standing pattern; `ref/RULES.md:14` says REVIEW-RESULT is never committed, and your merge drops it.
- `serve/test_fair.py` (14 tests) exercises `SAGUARO_FAIR_SLICE_S` semantics that `claim_yield` changed (`above=None` -> all waiters vs `level=prio` -> equals only). It is **not** a plan-named module, so I did not run it (brief: run only the plan's tests); flagging it for your pass since F1/F2 touch the same code.