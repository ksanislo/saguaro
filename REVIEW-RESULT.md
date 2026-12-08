# REVIEW-RESULT - kvp-glm: MERGE-WITH-NITS

Review of `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (7 commits: 65a4f92b1, ec81d69bf,
8c867dfe8, 114f7108b, f92258c31, 439da9a8f, 0f11c25b7) against PLAN-kvp-glm.md and REPORT-kvp-glm.md.
Read-only review: no code edited, nothing committed but this file. No GPU run, no engine run, no
nvidia-smi; CPU-only checks under scratch/review/ only.

**Verdict: MERGE-WITH-NITS.** No correctness bug found. Five nits and one observation below, none
verdict-changing; the change does what the plan asks (the QFN kv-priority design ported to the GLM
engine), the feature-OFF paths are byte-identical, the locking story holds under inspection, and the
coder's build claim re-verifies against the build tree.

---

## Findings by severity

### NIT-1 - the new refusal line prints "the caches at their floors" when the caches were never asked
`src/core/glm_model.cu:1165-1169`: the numbers line is gated only on `wanted > 0`, so a build with no
registered walk (a tool, a test - `kv_relief` answers 0, `include/maya/core/kv_relief.hpp:95-102`) now
prints "the latent cache's grow refused with the caches at their floors: ... 0.00 MiB given back" on a
refusal where no cache was ever asked. Misleading on exactly the paths the report calls "byte-identical
with the hook unregistered" (REPORT:39). Suggest gating the line on a registration, or wording it to
cover "asked and nothing given".

### NIT-2 - `want_more` runs on the range-error path and can underflow
`src/core/glm_model.cu:1135-1144`: if `ar.ensure` failed because the span runs past the arena (a
programming error, not a pin refusal - `include/maya/core/granule_arena.hpp:122-125`), the granule loop
can reach `at >= tot` and `tot - at` wraps (harmless under `std::min`, no UB), and `kv_relief` is asked
for bytes on a path where no give can help - caches get evicted for nothing before the same error
refuses again in round 1 (`:1148-1160`). Edge case only; consider skipping the ask when `err` is the
range error.

### NIT-3 - the failed-table-update restore comment overstates ("nothing reached the device")
`src/core/glm_fast_path.cu:1092-1093`: `ReliefUpd::upd` flushes a full batch mid-loop when
`nu == kMaxUpd` (`:955-958`), so when the final `up.flush()` fails after an earlier mid-loop flush
succeeded, some device table entries ARE zeroed while the host state is restored to "held" - the
device/host tables disagree until the boundary's duplicate-copy clean-up reconciles them. Rare
CUDA-error path and the engine is in trouble anyway, but the comment should say "the batch that failed
reached nothing; an earlier full batch may have landed".

### NIT-4 - the checkpoint step aborts on the first empty-buffer entry
`src/program/generate.cpp:2153-2154`: `if (freed == 0) break;` - a checkpoint whose buffers are already
empty (e.g. released by an earlier relief cycle whose driver entry outlived it) ends the whole step,
skipping later-LRU checkpoints that still hold buffers, and its tokens stay set so it is never skipped
past. Edge case; `ckpts[lru].tokens.clear(); continue;` would be sturdier (the loop still progresses -
`tokens.clear` removes it from the candidate scan at `:2150`).

### NIT-5 - `include/maya/core/kv_relief.hpp` has no trailing newline (EOF after `core`).

### OBSERVATION-1 - the relief lacks the boundary give's `!pf_bg` guard
The boundary give defers while a background prompt read is in flight
(`src/core/glm_fast_path.cu:7673`; the conv-preload path likewise at `:6788`, `:7027`);
`kv_relieve_ram_part` (`:1046-1128`) has no such guard. Inspection says it is safe anyway: the last
piece is freed only when every its slot is `kRFree`/`kRHold` (idle check `:1057-1060`), in-flight reads
are marked `kRLoad`/`kRDemote` (excluded from idle - `glm_fast_state.hpp:819-822`), every slot-state
writer checked (the `fast_service` route block, `:6132`) holds `F->mu` which the relief holds for its
whole body, and the `cudaDeviceSynchronize` at `:1102` drains every in-flight copy before `pin_free`.
But the asymmetry with the boundary give is deliberate-looking and untested - worth an explicit card
observation (a relief tier give beside a background prompt read), see the manager list below.

---

## What was verified (the brief's checks)

**Correctness.** `ReliefUpd` (`glm_fast_path.cu:937-997`) mirrors `fast_boundary`'s upd/flush lambdas
(`:7096-7140`) line for line - the same `F->upd_*` buffers, the same generation guard, the same
TAB_ZC branch, the same stream sync. `kv_relieve_ram_part`'s give mirrors the boundary give block
(`:7673-7718`): same idle check, same 16-slots-a-class floor, same kRHold table-zero + `ram_of` clear,
same `pin_free`/`pop_back`/resize, same `F->ram_bytes` and `GB.held`/`GB.give` accounting - so
SAGUARO_GLM_GIVE_BACK's grow-back ceiling (`gb_full`) stays honest, and "pinned parks never above their
pool" holds for the tier. `ckpt_release` (`:10081-10095`) mirrors the existing ckpt-drop pattern
(`:9942-9951`). The kv_pin retry (`glm_model.cu:1146-1160`) mirrors QFN's reactive relief
(`engines/qfn/src/core/layer.cpp:1309`: "round == 0 && host_relief(need) > 0 ... try the whole step
once more") - at most one retry, then the refusal with numbers. The elastic chain the report claims
verified-in-place is there: `ctx_reserve` (`generate.cpp:3976`) -> `release_idle` (`:3952`, the idle
conversation to a slot first) -> `seq_reserve_all`/`pool_give` (`glm_multi.cu:501`, floor
`n_exp_used + kSpares + 2` at `:507`). The plan's step-3 deferral (setup-side K/V reserve designed, not
coded) matches the QFN task's own scope split and is honest about why (no verified bytes-a-token
figure yet).

**Feature OFF / byte-identical paths.** Checked against the base (`git show
ec20e9978:src/core/glm_model.cu`): the base called `step()` on both the success and the failure path;
the new code calls it exactly once after the retry loop (`glm_model.cu:1163`) and `step()` stays quiet
when nothing pinned (`:1119-1124`) - a succeeding pin runs the loop once and behaves identically. No
new env read, no switch (matching QFN's merge). With the hook unregistered or a pin that succeeds, the
only difference is NIT-1's line on a refusal. The changed refusal strings
("no expert slots left", "no context memory left") are on refusal paths only. DS4/IK2/QFN untouched.

**Locks, threads, stdout.** `kv_relief()` copies the `std::function` under `kv_relief_mu()` and calls it
outside (`kv_relief.hpp:95-102`) - no lock held across the walk, no nested acquire.
`kv_relieve_ram_part` takes `F->mu` once (`glm_fast_path.cu:1051`). The report's load-bearing claim -
**no `kv_pin` caller holds `F->mu`** - re-verified at all 11 call sites (`glm_fast_path.cu:8248/8618/
10687/11015`, `glm_mtp.cu:367`, `glm_mtp_rows.cu:305/854/1044`, `glm_prefill.cu:2199/4603`,
`glm_rows.cu:288`): all at their functions' starts; `prefill_return`'s `F->mu` (`glm_prefill.cu:2096`)
ends before `prefill_half`'s pin (`:2199`). The two big `F->mu` holders - `fast_boundary` (whole-body
lock, `:6951`) and `fast_service`'s route block (`:6132`) - call nothing that reaches `kv_pin` (no such
call in `:6951-8244` nor in the service block). `cudaDeviceSynchronize` under `F->mu` cannot deadlock:
device work completes without the host mutex and no host callback path exists. Threads: the walk's
steps 2-3 are serve-thread-only (`generate.cpp:2117/:2128`); the Reader threads are joined
(`:3167/:3867`) before the scope guard (`:2164-2166`) dies at function end - no use-after-free of the
captured references. stdout: the only new stdout write is via `note()` (`:1564-1568`), the established
slot-message pattern, from the serve thread; every new relief message goes to stderr.

**Generated file.** `serve/qfn_engine.py` untouched (not in the diff). The generator rule never
engaged: this tree has no `tools/saguaro/extract_qfn_engine.py` and no `engines/qfn/serve/server.py` -
3b064de7d (ancestor of the base, verified) made `serve/qfn_engine.py` the source.

**Tests.** The plan names no test module, so none was run (per the task rule). No test pins the changed
refusal strings (grep over `tests/`, `serve/`, `tools/`: no hit) and the docs tests pin none of the
changed lines (`tools/test_settings_doc.py`, `tools/test_docs_new_engines.py`: no GIVE_BACK /
context-wins hit) - the report's claims re-verified. No committed test exercises the new code:
`kv_relief.hpp` is explicitly CPU-testable ("so a CPU test can hold it", `:63`) yet no test module was
added - same as the QFN precedent; noted, not held against.

**Paths, secrets, hygiene.** The diff touches 9 files, all in-repo; no secrets; code cites only
in-repo paths. 7 named-path commits, single author, zero attribution trailers (checked). The REPORT
commit (0f11c25b7) goes past the plan's "never commit REPORT/PLAN files" but follows the house
precedent (c6695fa19, d84e488d0, b74813f11 - same force-add past `info/exclude`, same justification)
and the task brief; the PLAN stays uncommitted.

**Build claim re-verified.** The coder's build tree (`scratch/build-kvp-glm`) is current with HEAD for
every changed file: `ninja -n` reports "no work to do" for `glm_model.cu.o`, `glm_multi.cu.o`,
`generate.cpp.o`, `glm_fast_path.cu.o` and `saguaro-glm`; the binary is 98,100,096 bytes exactly as the
report says; `generate.cpp.o`'s mtime (07:06:25) post-dates the last `generate.cpp` edit (07:04:40) and
the 439da9a8f commit (07:06:37). (223 other targets are pending - unrelated, build-id regeneration.)

**Review's own CPU-only runs.** `scratch/review/relief_probe.cpp` compiled
(`g++ -std=c++20 -Wall -Wextra -Werror -Iinclude`) and run: unregistered answers 0, a registered walk's
answer comes through, `nullptr` removes it - PROBE-OK. (The coder's identical probe was in
`scratch/kvp-glm/relief_check.cpp`, uncommitted.)

---

## GPU tests left to the manager

The REPORT's list stands (its lines 221-238), plus one addition from OBSERVATION-1:

1. `scratch/kvp-glm/run.sh` four phases on a low-memory box (tier / parks / floors / parallel).
2. Phase 3 with `RAM_MAX_GB` set: the refusal carries its numbers.
3. The QFN step-4 twins: solo 1M run; `--parallel 2` with two 150K+ conversations.
4. The CPU test modules in a tests-on build tree, one at a time, `CUDA_VISIBLE_DEVICES` empty
   (granule_arena_test, session_cap_test, glm_memory_test, conv_cache_test, glm_verify_commit_test,
   glm_beside_stream_test).
5. A normal-conversation regression pass (the relief is off every non-refusal path).
6. **NEW (OBSERVATION-1):** with `SAGUARO_GLM_GIVE_BACK=1`, a relief tier give beside a background
   prompt read (phase 2's parallel reads are the shape) - watch for a stale-table or a torn piece; the
   boundary give's `!pf_bg` guard is absent from the relief by design-or-oversight and the cards are
   where it gets decided.

## Tests run in this review

The plan names no test module - none run (rule). CPU-only: the hook probe above (compiled and run under
`scratch/review/`), the ninja currency checks, and source inspection. No GPU, no engine, no nvidia-smi,
no sub-agents; nothing outside the worktree read, listed or written.

This file committed named-path with -f past the shared `info/exclude` line that names REVIEW-RESULT.md
(the house way, per 024750af0 / 25c812538 / 8055342a6); nothing else edited or committed.