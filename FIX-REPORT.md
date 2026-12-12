# FIX-REPORT — solo-loop-removal (role: fixer)

Branch `saguaro/q1-solo-loop-removal`. Works through `REVIEW-RESULT.md` (verdict FIX-FIRST) against
`PLAN-solo-loop-removal.md`. No GPU was run or touched — every gate below is CPU-only. The card tests
are left to the manager and listed at the end. Each fix is its own commit (named paths, no `git add -A`).

## Summary

| # | finding (severity) | action | commit |
|---|---|---|---|
| 1 | two server tests fail on the stale "ordinary config gains nothing" assertion (Blocker) | **fixed** — both assertions now expect `--batch 1` | `4b9d97c52a` |
| 2 | step 1's RAM reclamation never fires on the default direct-admission path (High) | **fixed** — `ram_reclaim` gains an `adm_self` mode the admission's own loop uses | `25ce279245` |
| 3 | `carry_leg` / `carry` plumbing is dead code (Low nit) | **not changed** — lives in `serve/qfn_engine.py`, which the brief forbids hand-editing; see below | — |
| 4 | the "generated file" check does not apply in this tree (Info) | **acknowledged** — verified; nothing to change | — |

---

## Finding 1 — [Blocker, confirmed] two server tests fail

`parallel_args` now returns `["--batch", "1"]` whenever a config names neither `--batch`/`--slots` nor
`"parallel"` (step 3's intent). Two test modules still asserted an ordinary config gains nothing:

- `serve/test_qfn_repeatable.py:42` (`RepeatableConfig.test_off_by_default`)
- `serve/test_qfn_pool_cores.py:16` (`PoolCoresConfig.test_off_by_default`)

both expected `engine_args({"args": ["--pack", "p"]}) == ["--pack", "p"]`, which now returns
`["--pack", "p", "--batch", "1"]`.

**What I changed.** The production behaviour is the intended one (the report and the plan both say the
server passes `--batch 1` for a config that does not name it), so I updated the two assertions to expect
`--batch 1` and reworded their comments to say the one-slot truth, matching the two assertions the coder
had already updated (`test_parallel_still_works_without_repeatable`, `test_batch_zero_kept`).

**Verified (CPU-only).** `serve/test_qfn_repeatable` 25/25 OK (was 24/25), `serve/test_qfn_pool_cores`
5/5 OK (was 4/5). Committed `4b9d97c52a`.

---

## Finding 2 — [High, verify] step 1's RAM reclamation never fires on the default path

Step 1 added a `ram_reclaim` retry loop to `slot_admit_fit` so "the engine always backs a slot when
nothing else runs". On the default direct-admission path it did not fire: `adm_run` sets `adm_active`,
`in_prompt_read` (and `conc_serving`) **before** it reaches `slot_admit_fit`, so `ram_reclaim`'s busy
guard returned `2` and the new loop broke on its first pass. It only reclaimed on the old-way
`copy_to_slot` path. Step 4 then made `_leave_slot` **fail** the request when nothing else runs, so a
direct "no RAM" refusal became a request failure rc5 would have answered — the plan's step-1 bar was not
met on the path that runs by default.

**What I changed** (`engines/qfn/src/program/generate.cpp`, commit `25ce279245`). `ram_reclaim` gains a
second parameter, `adm_self`, set only by `slot_admit_fit`'s own loop (`ram_reclaim(b, true)`):

- **Busy guard.** For `adm_self` the guard skips `conc_serving || in_prompt_read || adm_active` — on the
  direct path those are the admission's **own** run flags, and the card is drained there (`pipe_drain`
  runs before the fit, and `adm_quiet` confirms no queued read beside it), so they are not "another read
  or window in flight". The guard still returns `2` for `share_live`, held reads (`cy_held_n > 0`) and a
  window in flight (`pipe_inflight()`) — genuine concurrent work is left alone.
- **Idle-slot park skipped.** For `adm_self` the scan for a parkable idle slot does not run, so the mode
  gives back the **conversation cache's oldest** instead (`conversations.evict_oldest()`). This is both
  what the plan's step-1 asks for ("rest idle slots, then shrink the cache to its floor") and what is
  safe here: the drop loop above `ram_reclaim` has already rested every idle slot the fit may drop, and
  the only conversation a park could still reach is the one the fit was told to **keep** (the prompt's
  resume source, `adm_keep`, P125v). A single `keep` argument cannot protect both the admitting slot `b`
  and `adm_keep`, so skipping the park is the way to back the slot without ever dropping the resume
  source or the slot being admitted. Each pass still gives back one finite thing (one cached
  conversation), so the loop terminates.

`slot_grow_or_end` (a decoding slot's grow) and `solo_host_fit_r` (the solo session) keep the strict
guard — they call `ram_reclaim(..., false)`, unchanged behaviour. The `copy_to_slot` path already passed
the guard (its flags are false there), so relaxing it for `adm_self` does not change its outcome; it now
takes the conversation-cache route rather than a redundant park (the drop loop has run there too).

**Verified (CPU-only).** `bash scratch/syntax_check.sh` OK (generate.cpp parses clean),
`tools/check_hip_compat.py` OK, `tools/check_non_linux.py` 30/31 OK (`mtp.cpp` skipped — no ggml.h
checkout, same as before). Committed `25ce279245`.

**Needs the manager's card** (no GPU here): test 7 (no-room fallback) and test 1 (one-mode soak), listed
at the end. This is a memory-reclamation change I could not run on a card; the guard keeps every
concurrent-work condition that could make reclamation unsafe, but the card run is what confirms it.

---

## Finding 3 — [Low nit] `carry_leg` and the `carry` plumbing are dead code

Confirmed as reported: `carry_leg` (`serve/qfn_engine.py:4318`) has no call sites left in the tree;
`carry` is initialised empty at `:2170` and never mutated, so the `if carry and ...: add_carry(...)` at
`:2454-2455` never runs and `add_carry` (`:4327`) is inert. No behaviour impact.

**What I did NOT change, and why.** All of it lives in `serve/qfn_engine.py`. The brief is explicit:
"Never edit `serve/qfn_engine.py` by hand: change `engines/qfn/serve/server.py` and run
`tools/saguaro/extract_qfn_engine.py`." That prescribed workflow no longer exists in this tree — I
verified `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` are both absent, and commit
`3b064de7d9` ("serve/qfn_engine.py is the source; delete Strata's dead server") deleted the generator,
`tools/run_qfn_serve_tests.py` and `engines/qfn/serve`, stating "The generated file is now edited
directly." So the only way to remove the dead code is to hand-edit the one file the brief forbids
hand-editing.

For a no-behaviour-impact nit that the reviewer themselves graded "cleanup candidate for a follow-up",
I did not override an explicit prohibition on my own judgement. The dead code is harmless (unreachable,
no effect on any request), so leaving it costs nothing; removing it by hand would bypass the control the
brief put in place. **Recommendation:** delete `carry_leg`, `add_carry`, the `carry = {}` init and the
`if carry and ...` block in a follow-up that is allowed to touch `serve/qfn_engine.py` directly (or, if
a generator is ever restored, through its source).

---

## Finding 4 — [Info] the "generated file" check does not apply in this tree

Acknowledged and verified: there is no generator in this tree (see finding 3). `serve/qfn_engine.py` is
a hand-edited source here, so the brief's "changed only via its source + generator" requirement has no
generator half to satisfy. No action taken. (This is also why finding 3's dead code could not be removed
through the prescribed path.)

---

## Gates run (all CPU-only, no GPU touched)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK — generate.cpp parses clean (after the finding-2 edit) |
| `python3 tools/check_hip_compat.py .` | OK |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as the review |
| `serve/test_qfn_repeatable.py` | 25/25 OK (was 24/25 — finding 1 fixed) |
| `serve/test_qfn_pool_cores.py` | 5/5 OK (was 4/5 — finding 1 fixed) |
| `serve/test_qfn_q36_config.py` | 6/6 OK (no regression) |
| `batch_gate_test.cpp` (compiled + run, header-only) | 17 checks OK (unaffected by these changes) |
| `repeatable_test.cpp` (compiled + run, header-only) | OK (unaffected by these changes) |

The two C++ header tests exercise `batch_gate.hpp` / `repeatable.hpp`, which these fixes do not touch;
they are re-run only to confirm the review's gate set is still green.

---

## GPU / card tests left to the manager

None run here (no GPU, per the rule). They are `REPORT-solo-loop-removal.md` "The exact card test to
run", items 1-12; build fresh (new build dirs only) for CUDA, HIP and Metal. The two that bear directly
on these fixes are marked.

1. **One-mode soak, the bar test** — default single-GPU config, no `"parallel"`: engine starts with
   `--batch 1`, server does not warn; card benchmark vs 1.3.6-rc5 (lone chat, two chats, long prompt
   beside a decoding chat, 32K context, idle VRAM give-back). Bar: nowhere slower than rc5.
   **(finding 2 — the reclamation change rides this soak.)**
2. **PcieAuto under one slot** — lone chat's stderr shows `PCIe share: the CPU pool takes ...` after ~48
   windows; never under `"parallel": 4`.
3. **Tail-skip default** — `SAGUARO_ROUTE_TAIL_SKIP=7 is ON` for the single-place install; absent under
   `"parallel": 4`.
4. **Repeatable** — `"repeatable": true`: engine line reads `batch 1 (the one slot)`; same prompt twice
   across restarts gives identical tokens; `"parallel": 4` beside it is said-and-ignored.
5. **Pictures** — image conversation reads into its slot (`BRA 1`), later turns continue; measure the
   per-turn re-read cost (step 2's trade-off).
6. **Mac (Metal) — the known regression** — a chat left alone decodes in its slot without drafts
   (`lone_in_main` retired); quantify against rc5's drafted main-context path.
7. **No-room fallback** — fill the card so an admission fails (`BADM 0 ram`/`solo`): with another request
   running the server waits and retries the slot; with nothing running the request fails `ram`/`vram`.
   **(finding 2 — this is where the reclamation firing shows; confirm the direct path now reclaims.)**
8. **logit_bias** — a request with `logit_bias` is refused by the server; the engine never sees it.
9. **Start-up refusals** — `--serve` with no `--batch` or `--batch 0` → exit 2; `--loop-adapter` with
   `--batch` → exit 2; `--repeatable` with `--batch 2` → exit 2 naming `--batch`.
10. **GEN > 1 on the control lines** (a manual client) — `ERR GEN: the solo decode loop is gone ...`.
11. **The old way still answers** (the path that keeps the first round) — `SAGUARO_SLOT_ADMIT=0` →
    `BQ 0` → GEN 1 read in the main context → first token → `BADM <slot> 1` → the slot continues; the
    answer must match rc5 byte for byte.
12. **CI unit tests** — the four updated test modules. All are CPU-only and were run here (above); CI
    should still run them. Finding 1 needs no card.