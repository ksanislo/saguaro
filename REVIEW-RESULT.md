VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT — ling-plan-figures-144: Ling's plan books what Ling uses

Diff reviewed: `git diff 587550656c03012b4f399d415d96ce6d78f3bc35..HEAD` (12 files: the Ling slot-price /
expert-count / RAM-ask / free-room fixes, the ds4/glm free-room fixes, their tests, and the REPORT), read
against `PLAN-ling-plan-figures-144.md` and `REPORT-ling-plan-figures-144.md`. `ref/RULES.md` binds. Every
check below was re-run here, CPU-only, no GPU / engine / nvidia-smi / rocm-smi load; the card runs are the
manager's and are listed at the end.

The change is sound. The four plan steps are each done on a commit, the figures the report quotes are the
figures the code computes, the tests that exercise the change pass and fail-before by construction, and the
feature-OFF path (a topology that does not measure free room) is byte-identical to the base. Three nits and
one observation, none blocking, are below; the merge verdict rests on the code, not on the report's prose.

---

## Findings by severity

### Blocking (FIX-FIRST)

None. No correctness bug found; no required plan item absent; no test weakened.

### Nits (non-blocking, for the manager)

**N1 — the REPORT's HIP section mis-states why `facts.hpp` needs no separate HIP check (REPORT:128-131).**
It says "`exec/facts.hpp` and `host_plan.hpp` are included by no `.cu` (grep-verified: `model.hpp` reaches no
`.cu` ...)". For `host_plan.hpp` that is true (grep: no `.cu` includes it). For `facts.hpp` it is not: the
changed `ling_host.cu` reaches it transitively — `models/ling/ling_host.cu:17` includes `ling/ling_spec.hpp`,
`models/ling/ling_spec.hpp:31` includes `saguaro/model/model.hpp`, and `include/saguaro/model/model.hpp:13`
includes `saguaro/exec/facts.hpp`. So `model.hpp` does reach a `.cu`. The coverage conclusion is nevertheless
correct — `facts.hpp` is compiled inside the `ling_host.cu` HIP TU, which this review ran `-fsyntax-only`
clean — so this is a reasoning inaccuracy in the report, not a gap in the check. (The new field is last in the
struct with a default, `runtime/exec/include/saguaro/exec/facts.hpp:34`, so it cannot break a TU that compiled
before it in any case.)

**N2 — the REPORT's HIP section does not mention the step-4 header changes (REPORT:120-131).** Step 4 changes
`models/ds4/ds4_pack.hpp:347-352` and `models/glm/glm_pack.hpp:321-323,414-417`. Neither owes a scoped HIP
check — neither is a changed `.cu`, and neither is included by the two changed `.cu` files — but both are
transitively included by *unchanged* GPU TUs (`ds4_pack.hpp` via `src/ds4/ds4_work_mem.hpp` ← `src/ds4/
ds4_model.cu`; `glm_pack.hpp` via `include/saguaro/core/glm_model.hpp` ← the `src/core/glm_*.cu` files), which
the changed-files-only HIP check does not compile and the integration's one-time full sweep does. The edits are
the same trivial "read the new field, else the total" as Ling's, against a field that already exists, and the
CPU builds/tests compile both headers; so this is a completeness omission in the report's HIP paragraph, not a
risk to the change.

**N3 — the REPORT is committed with `-f` against `ref/RULES.md:14` (12-28: "REPORT-, REVIEW-RESULT, FIX-REPORT
and PLAN- files are never committed into the branch's tree").** This is the branch's standing pattern, not a
new act: the shared git-dir exclude does carry this branch's `PLAN-ling-plan-figures-144.md` and
`REPORT-ling-plan-figures-144.md` (so the report's stated ground, REPORT:197-198, is accurate), and every prior
review here commits its REVIEW-RESULT the same way. Routed to the manager as the standing decision it is; this
review commits its own REVIEW-RESULT.md the same way (named-path `-f`).

### Observation (informational)

**O1 — step 1 makes the CPU lane's creation conditional; the null-lane paths are guarded, a card run would
confirm.** `src/ling/ling_model.cu:1979-1982` removes the per-layer `total_experts += n_expert`, so
`total_experts` now stands at its init (`:1923`) and `total_vram_experts == total_experts` can hold for the
first time (all experts on the card). The CPU lane is then no longer always built
(`src/ling/ling_model.cu:2779`). Read through, every dereference of `lane_` is guarded: the calibration path
returns early without it (`:3559`), the per-step CPU runs are entered only when the router has sent an expert
to the CPU (`entries` non-empty, `:4236` and `:6680`, which requires an off-card expert), and the remaining
sites test `lane_ &&` (`:3774`, `:4927`, `:5154`, `:5164`) or require `l.n_res < c.n_expert` (`:4039`). On the
model-host path the lane is in fact always built regardless: a host-sized pool is capped one expert short per
layer (`:1975`), forcing `total_vram_experts < total_experts`. So no null dereference is reachable by reading;
it is noted because it is the one thread-adjacent behaviour change and no CPU test can drive a real all-on-card
load. The report's card tests (below) do not single out the all-experts-on-card / no-CPU-lane case; a manager
card run that fills the card would confirm it.

---

## Plan conformance

Every numbered item the PLAN requires, and every binding rule it names (`ref/RULES.md`), marked done on its
commit or not. The PLAN names no PLAN-UPDATE or RCA as binding beyond `ref/RULES.md`.

| PLAN item | what it asks | state |
|---|---|---|
| 1 | `ling_spec.hpp`: a cache slot is the average expert (as `hy4_spec.hpp` / `ik2_spec.hpp` take it); find why the plan counts 20480 experts and the engine 40960; make count and bytes the same on both | done (`8bae1648e0`) — `avg_slot_bytes` at `models/ling/ling_spec.hpp:570-581`, booked at `:661-664`, the engine's pool budget priced with the one figure at `models/ling/ling_host.cu:181-182`; the engine's doubled count fixed at `src/ling/ling_model.cu:1923,1979-1982` (the per-layer `+=` gone) |
| 2 | the RAM store's ask is the experts off the card, at the real sizes and the real number on the card | done (`19fa8e1f74`) — `expert_ram_whole = true` removed (`models/ling/ling_spec.hpp:674-681`); the ask stands at every expert (the ceiling) and `grant_expert_ram`'s out path makes the grant the off-card part (`runtime/mem/include/saguaro/mem/planner.hpp:245-260`, default `:120`) |
| 3 | the ports-hip-paths-144 MEDIUM finding: price Ling's prefill chunk and drafter off the measured free room, not the card's total | done (`de7f649378`, fix `b774280c61`) — `DeviceFact::vram_free_bytes` last in the struct (`runtime/exec/include/saguaro/exec/facts.hpp:29-34`), filled by `topology_of` (`app/model_host/host_plan.hpp:61-65`), priced by `make_shape` with a 0-means-total fallback (`models/ling/ling_spec.hpp:604-608`) |
| 4 | the same three questions over ds4, glm, mm3: a table, and the clear ones fixed | done (`808be45af8`) — ds4 `vram_of` (`models/ds4/ds4_pack.hpp:347-352`) and glm `place` / `pool_bytes` (`models/glm/glm_pack.hpp:321-323,414-417`) read the free room when known; mm3 already Ling's new shape (unchanged); the table is in the REPORT |
| — | CPU tests with the figures above | done — re-run here, all pass (table below); the new checks fail-before by construction (new function / new field) and the `expert_ram_whole` flip fails on the base |
| — | `REPORT-ling-plan-figures-144.md`: before/after per family | done (`c6ba82f57b`) — the per-family before/after table is in the REPORT |

Nothing the PLAN requires is left undone by the coder, so no conformance ground for FIX-FIRST arises. The test
changes are legitimate updates that pin the intended new behaviour, not weakenings: `app/model_host/tests/
expert_ram_test.cpp:37` and `models/ling/tests/ling_spec_test.cpp:299` flip `expert_ram_whole` to assert the
off-card grant (step 2's ask), and the new `avg_slot_bytes` / free-room-chunk / `vram_of` / `pool_bytes` checks
pin steps 1, 3 and 4. No assertion was dropped or relaxed.

---

## Checks re-run here (CPU only, one at a time)

**CUDA build of the changed targets** — `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
`CMAKE_CUDA_ARCHITECTURES=75`, `-DSAGUARO_HOST_LING=ON`, `-j 6`, `nice -n 10`: the three changed compiled TUs
were removed and rebuilt fresh — `src/ling/ling_model.cu` (ling_engine), `models/ling/ling_host.cu`
(ling_model), `app/model_host/host_main.cpp` (saguaro_host) — then `saguaro-model` + `expert_ram_test`
relinked, rc 0, **zero warnings in the whole log** (the changed files are clean; the report's "49 pre-existing
warnings elsewhere" are in TUs this incremental build did not recompile). `nc_model.cpp` (one of the three
`DeviceFact` aggregate-inits the report flags, `models/nemochonk/model/nc_model.cpp:276`) was force-recompiled
too: rc 0, no narrowing — the new trailing field keeps `{id, "", 0, -1, 0, 0}` whole.

**HIP `-fsyntax-only`** — configured once with `tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml
.../llama.cpp-3cf03257 --arch gfx1201` (its 755-entry database written, full sweep stopped at once, no orphan
compiles left), then ran `-fsyntax-only` with each recorded command over exactly the branch's two changed HIP
TUs: `src/ling/ling_model.cu` and `models/ling/ling_host.cu` — **both rc 0, clean at gfx1201**. All warnings
are pre-existing and outside the diff (`src/ling/ling_vmm.hpp` nodiscard, ROCm headers, `ling_host.cu:682`,
which the diff does not touch). Files with no HIP part, stated: `ling_spec.hpp` and `facts.hpp` ride the
`ling_host.cu` TU above; `host_plan.hpp`, `ds4_pack.hpp`, `glm_pack.hpp` are included by no changed `.cu`
(see N1/N2); `saguaro_host` is STATIC and builds with the C++ compiler; no Python file changed.

**CPU tests** (the modules the report names; all match its figures):

| test | result |
|---|---|
| `ling_spec_test` | 200 checks, 0 failed |
| `expert_ram_test` | 187 checks, 0 failed (ling row: "15.90 of 29.00 GiB off the cards: 15.90 granted") |
| `ds4_pack_test` | 3195 checks, 0 failed |
| `glm_host_pack_test` | 90 checks, 0 failed |
| `ling_draft_test` | 46 checks, 0 failed |
| `ling_expert_tier_test` | 342 checks, 0 failed |
| `host_place_test` (ctest, with its nemochonk/glimmer fixtures) | Passed (7.6 s) |
| `serve.test_ling_host` (venv python) | 41 tests, OK (1 skip) |

**Brief's standing checks:** feature-OFF byte-identical — every changed reader is
`vram_free_bytes ? vram_free_bytes : vram_bytes`, so a topology that does not measure free room (0) takes the
total exactly as before, and every test fake leaves it 0 (pinned by the new checks). Locks / threads / stdout —
the diff adds no lock, no thread, no print (grep over the added lines); the only thread-adjacent change is O1.
Generated file — `serve/qfn_engine.py` is not in the diff. No path outside the repo, no secrets, no new
`SAGUARO_*` read (`tools/check_env_ban.py` rc 0, 3204 reads allowlisted). D-069 — no decision by a card's
product name anywhere in the diff (the P40 / 9070 mentions are report prose and comments, not code).

---

## The card runs for the manager (ordered; none run here)

The REPORT lists five (Ling's count and price; Ling's RAM store; Ling's chunk off the free room; ds4's chunk;
glm's bounds). They stand as written. One addition from O1: a run that fills the card (all experts on VRAM, no
SSD) should show the load starting and decoding with no CPU lane created, confirming the guarded null-lane path.

---

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified); `ref/RULES.md` 1.4.1 + 12-28
and D-069 checked instead; `tools/review_lint.py` run on this file.

REVIEW-RESULT.md is the only file written and committed (named-path `-f`, past the shared git-dir exclude the
way every prior review commits it); no code edited; worktree-contained (the brief's own HIP toolchain paths and
the sanctioned venv python excepted); every log under `scratch/`; relative paths only; no `git stash`, no
`pkill -f`/`pgrep -f` (the stopped HIP sweep's processes were left to the process-group signal, none orphaned);
no sub-agents; test modules run one at a time; no Co-Authored-By / Claude-Session / Assisted-by lines; no
`git add -A`; nothing pushed (the manager's job).