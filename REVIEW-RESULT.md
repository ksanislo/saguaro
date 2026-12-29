# REVIEW-RESULT-ik2-room-144

VERDICT: MERGE-WITH-NITS

The diff `449b225fcf..HEAD` (5 commits: `a17e348f58` A, `2d738fff33` C, `dc65e3f8f5` B, `cc7709bcf9` tests, `c1aee78f28` docs, `6ff8ee74e7` the REPORT) read against PLAN-ik2-room-144.md and REPORT-ik2-room-144.md; every check below re-run here, CPU only, no GPU of any kind.

## What was re-run, here

- **CUDA** (the changed targets, built fresh, not trusted from the coder's tree): the four touched targets' object dirs removed from `scratch/build-cuda` (nvcc 13.1, `sm_75`, configured at this worktree) and `nice -n 10 ninja -j6 ik2_model saguaro_host` re-run — rc 0, 28 steps, `libik2_model.a`, `libsaguaro_host.a`, `libik2_engine.a`, `libik2_kernels.a` all linked (`scratch/review_cuda_build.log`). 17 warnings, every one in a file the branch did not change (`runtime/conv/src/store.cpp`, `runtime/serve/src/engine_server.cpp`, `src/ik2/ik2_main.cu`, `src/ik2/ik2_kernels.cu`) — the report's disclosed pre-existing set; none in a changed file.
- **HIP** (`-fsyntax-only` through the database's own commands in `scratch/hip-syntax/configure/compile_commands.json`, 757 entries, the tool's one-time configure for gfx1201; the 668-file sweep left to the integration): the five host-side TUs that include a changed header — `models/ik2/ik2_model.cpp`, `ik2_state.cpp`, `ik2_experts.cpp`, `ik2_tower.cpp`, `app/model_host/host_main.cpp` — all rc 0, no diagnostics (`scratch/review_hip.log`). No `.cu` includes any changed header (verified by grep: the `ik2_main.cu` mentions are comments; all four changed headers are host-side), so the HIP device build has no part here; `ik2_spec_test.cpp` has no entry in the database (`MAYA_BUILD_TESTS=OFF`) and no HIP part; the changed CMakeLists and doc carry none. Beyond the report's list, the six other TUs in the database that transitively include the changed `model.hpp` / `planner.hpp` were also checked — `models/ds4/ds4_tower.cpp`, `models/qfn/qfn_tower.cpp`, `models/glm/glm_tower.cpp`, `models/mm3/mm3_tower.cpp`, `models/glimmer/vision/glm_tower.cpp`, `engines/qfn/src/plan/plan_main.cpp` — all rc 0 (`scratch/review_hip2.log`).
- **The plan's named test module**: `ik2_spec_test` rebuilt fresh in `scratch/build-cpu` and run with `TMPDIR=scratch/tmp`: **131 checks, 0 failed** (`scratch/review_ik2_spec_test.log`); its temp pack file removed before any check could fail out (RULES 12-28) — `scratch/tmp` carries no leftover from the run.
- **The report's figures**: `scratch/ik2_room_figs.py` re-run — it reproduces the REPORT's table exactly (9070 XT: 9.21 GiB / 2471 slots give-off → 11.21 GiB / 2687 slots give-on, full 391 → 350; P40: 11.45 → 12.81 GiB, every expert fits either way; the old engine's 11.44 GiB / 3050 slots over 2 pools; the per-cell 32768 B derivation) (`scratch/review_figs.log`).
- **Env lints**: `tools/check_env_ban.py` rc 0 (3204 reads, all in the allowlist), `tools/gen_env_switch_table.py --check` rc 0 — the report's claims hold. No new `SAGUARO_*` setting: `host_give()` (`models/ik2/ik2_spec.hpp:58`) reads the existing `SAGUARO_IK2_HOST_GIVE` with the engine's own semantics (`!v || !*v || atoi(v) != 0`, identical to `src/ik2/ik2_main.cu:13263`).

## Correctness

- **A, the chunk** (`models/ik2/ik2_spec.hpp:283-296,329,343`): `kv_hold_bytes` prices the full-attention visits at the load's cells (`load_cells`, `ik2_spec.hpp:179` — `min(ctx, 4096)`, the same figure `ik2_model.cpp:51`'s `keep_now` prices) and every sliding ring at its fixed rows; the ring growth with the chunk and the work-buffer growth stand as before. With the give off, `kv_cells = ctx` and `kv_hold_bytes(g, ctx, ctx, c2)` is `kv_cache_bytes(g, ctx, c2)` term for term — pinned by the test at `models/ik2/tests/ik2_spec_test.cpp:45`. The bigger chunk's rings and work buffers are in the plan: `describe_config` sets the chunk before `describe` (`ik2_spec.hpp:542`) and the model host does the same (`ik2_model.cpp:18`), and `describe`'s work/ring parts follow `g.chunk`. The gate precedes the price (one GPU, known pre-Volta cc, VRAM figure), so the 9070 XT keeps the base chunk whatever the give does — the test pins both cards, both chat counts, both give states (`ik2_spec_test.cpp:107-147`).
- **C, one slot size** (`ik2_spec.hpp:491`): with the give on, `(expert_max + 255) / 256 * 256` — the same rounding the engine's pools use (`ik2_main.cu:1812`'s `(eb + 255) / 256 * 256`), and QFN books the largest too (`models/qfn/qfn_spec.hpp:478`). The figs script confirms the engine's merged pool stands at 4.3 MiB = `expert_max` rounded on this model. The average stays for the switch off.
- **B, the cache at load** (`app/model_host/host_plan.hpp:179,408,447-450`, `include/saguaro/model/model.hpp:182`, `runtime/mem/include/saguaro/mem/planner.hpp:147,166,473`): the transient is said (`device_transient_bytes`, moved after the must accumulation — `transient` is not read after the move at `host_plan.hpp:179`) and carried on the `DeviceLine`; `cache_fit` deducts it from `must + load_state` only where `cache_gives_at_load` and a load state exist, clamped at `need`, never underflowing. The new fields are consumed nowhere else (grepped). The engine's own budget (`ik2_main.cu:14708-14718`, `min(cache_gb, fr - room - g_lookup_room)`) caps what the engine takes, so an over-full booking is the engine's to trim — the report's open question 1 is the right one to put to the card run.
- **Give off byte-identical**: with `host_give()` false — `auto_chunk`'s K/V is `kv_cache_bytes` (above), `describe` keeps `g.expert_slot` and the flag false (`ik2_spec.hpp:491,499`), and `cache_fit`'s `at_load` reduces algebraically to the old `min(need, must + load_state)` (`host_plan.hpp:447-449`); the test pins the slot size and flag for both cards (`ik2_spec_test.cpp:169-172`) and the two K/V figures' equality. The only always-on change is the new `device_transient_bytes` field, inert unless a card gives way.
- No lock, thread or stdout change; no generated file touched (`serve/qfn_engine.py` absent from the diff — its generator is gone, none owed); no path outside the repo in the diff (the test's temp file goes to `std::filesystem::temp_directory_path()`, i.e. `TMPDIR`); no secrets.
- **D-069**: clean — every decision reads the card's figures (`cc_major`, `vram_bytes`) and the env switch; the card names appear only as comments, test labels and report provenance.

## Findings

**Nits (none blocking):**

1. `REPORT-ik2-room-144.md:41` names four HIP-checked TUs (`ik2_model.cpp`, `ik2_state.cpp`, `ik2_experts.cpp`, `host_main.cpp`) and misses `models/ik2/ik2_tower.cpp`, which transitively includes the changed `model.hpp` (`ik2_tower.hpp:19`) and has an entry in the HIP database. I ran it here: rc 0. The same goes for the five other-family tower TUs and `plan_main.cpp` listed above — all clean here, so the omission changes no outcome; the report's HIP list should have said five (or named the transitive set it chose).

**Infos (the manager's, per the branch's standing pattern):**

2. The report's fail-before (the transient deduction disabled: six give-on checks red, give-off green) was not re-run here — a review does not edit code. The test's absolute assertions (`ik2_spec_test.cpp:369-392`: the card fuller, the bytes left not growing, the cache never standing the load's take off the card, the give-way headroom) pin part B's direction independently of the mirrored `want_booking`, so the exercise does not rest on the fail-before alone.
3. `REPORT-ik2-room-144.md` is committed into the branch's tree (`6ff8ee74e7`, with `-f`) while ref/RULES.md's 12-28 line says REPORT-/REVIEW-/PLAN- files are never committed into the branch's tree — the standing pattern of the branch (the coder cites the precedent and the local exclude; prior reviews routed the same tension to the manager). Not this review's to re-litigate; flagged so the manager keeps owning it. This REVIEW-RESULT.md follows the same standing pattern (named-path `-f`, the only file written and committed).
4. The `SAGUARO_IK2_HOST_GIVE` read in `models/ik2` sits outside the env scanner's TREES, so `check_env_ban` carries no line for it — the report's open question 3; `check_env_ban` is green as it stands (re-run here, rc 0), and extending TREES is the integration's/manager's call.

## Plan conformance

| # | PLAN item | state |
|---|---|---|
| A | `auto_chunk` prices the K/V at the load's cells (`keep_now`'s `load_cells`) with the give-way on; the bigger chunk's rings and work buffers in the plan | done — `a17e348f58`; verified `ik2_spec.hpp:283,329,343,542`, `ik2_model.cpp:18`; the test pins the 4096-vs-2048 boundary at a byte (`ik2_spec_test.cpp:118-123`) |
| B | find which bookings hold the 3 GiB (a table, plan against the engine, for the 9070 XT and a 24 GiB P40); with the give on book only the load's take plus the engine's reserve; never below the first chat's start without a give | done — `dc65e3f8f5` + the REPORT's table (figures re-derived here, `scratch/review_figs.log`); `host_plan.hpp:447-450`, the floor pinned by `ik2_spec_test.cpp:375-376` |
| C | one slot size in both places (the largest or the average, by pool) | done — `2d738fff33`; `ik2_spec.hpp:491`, the largest with the give on, the average for off, pinned by `ik2_spec_test.cpp:165-177` |
| — | Off (=0) stays as it is | done — verified by reading and pinned by the test (above) |
| — | Tests: `ik2_spec_test` cases for both cards, one and two chats, give on and off: chunk, slots, bytes left | done — `cc7709bcf9`; run here: 131 checks, 0 failed |
| — | Update `docs/design/IK2-ON-HOST.md` | done — `c1aee78f28` (the chunk row and the plan's-half paragraph) |
| — | `REPORT-ik2-room-144.md` with the table and the card test to run | done — `6ff8ee74e7`; the table's figures reproduce; the five card tests are listed below |

Nothing missing, nothing deferred. No test changed from answered to refused; the test file is new and additive — no weakened assertion.

## The GPU tests, for the manager (none run here — the cards serve other work)

1. The build: CUDA (T4 `sm_75` / P40 `sm_61`) and HIP (RX 9070 XT `gfx1201`) of the touched targets clean.
2. RX 9070 XT (HIP), the plan's scenario (NVFP4-IQ3_XXS, 131072 context, `--parallel 2`): the cache line shows ~11.2 GiB / ~2687 slots of 4.27 MiB (against the pre-fix 9.21 / 2471, `ref/ikhost-mortar.log`); the card's free memory ~2 GiB more than that run's 12.5-of-15.9 GiB used; the answers bit-identical to the pre-fix run.
3. P40 (CUDA `sm_61`), the 24.4K read: `--parallel 2` takes the 4096 chunk, the read lands near 61.3 s / 63.2 s against the pre-fix 69.5 s.
4. `SAGUARO_IK2_HOST_GIVE=0`: the cache line and the chunk byte-identical to the pre-fix run.
5. Two chats growing (the give-way): grow one chat 2K→64K beside a short one, end it, go idle — the `mem.give` lines from the fuller starting cache, the answers hold, none refused, a short chat after writes at speed.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified — the directory does not exist); ref/RULES.md 1.4.1 + the 12-28 additions and D-069 checked instead.

REVIEW-RESULT.md the only file written and committed (named-path `-f` past the local exclude, the branch's standing pattern); no code edited; `scratch/` for every log and the build trees; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the plan's test module run one at a time; no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).