# REPORT-port-hy4-lend — HY4_LEND ported (upstream PR #1432, mw00/project-maya): +34/63% decode on sm_75 16 GB cards with the CPU lane carrying most experts

Port of upstream PR #1432 (the HY4_LEND family's measured iteration — #1311 `--lend` and #1317 `HY4_ARENA_LEND` are
superseded and NOT double-ported, per REPORT-up-maya-1207.md §3 item 3 / §5 hy4) onto saguaro/dev, as top-10 item 3
(#1432) of the intake survey. The PR's 8 commits (55d67f2d1..0b34fd269, base 840462141, all by Drew) are ported in
full: the header + host test, the kernels' lent slots, the model side, the kernel test's lent cases and the docs rows.
Switch: **SAGUARO_HY4_LEND, opt-in (`=1`), default OFF** — the plan's rule: answers can differ with it on (an expert
that moves between the VRAM and the CPU lane changes the answers' last bits, as with SAGUARO_HY4_HOT; upstream's own
docs row says so), so it ships off until the fleet's cards A/B it. Target: 1.3.6 (VERSION is 1.3.5-dev; the version
bump is the release's, not this branch's).

## 0. The plan's conditional question, answered first

The report grades #1432 a plain **PORT** (not "evaluate", not conditional), so the port went ahead. But the report's
fit claim — "our 4x T4 Hy4 = the same shape (most experts on the CPU lane)" — needs one correction for the manager,
found while writing the card script:

- The fleet's 4x T4 Hy4 config (`configs/Hy4-Flash-Maya-S-IQ2_S.json`) runs **`--tp 4`**, and HY4_LEND's gate
  **refuses tensor parallel** (`INFO lend: off (tensor parallel)`, hy4_lend.hpp's `lend_off_reason`). That row also
  holds **85% of the experts in VRAM** (docs/HY4-FLASH.md's Speed table), the opposite of upstream's measured shape
  (13% in VRAM). On the fleet's TP config the switch is inert: it refuses itself and on == off. The card script's
  `T4TP=4` arm proves exactly that on the card.
- The shapes where lending CAN fire here: a **non-TP Hy4** — the single RX 9070 XT row (docs/AMD_SAGUARO.md: builds
  and runs, one card, the experts mostly on the CPU lane — lending's shape) and a 4x T4 **layer split** (`--tp auto`
  / off, the engine's own choice on "any other set of cards"). The card script's default shape is the engine's own
  (non-TP) for that reason.

So the port stands (upstream's design, ported exactly); its value on our fleet is a card question, not a code
question, and the grading batch says so per class.

## 1. What changed (8 files, 5 named-path commits on saguaro/q1-port-hy4-lend)

| Commit | Files | What |
|---|---|---|
| a4b63a9fe (step 1) | src/hy4/hy4_lend.hpp (new), tests/hy4_lend_test.cpp (new), CMakeLists.txt | the bookkeeping with no GPU in it: `slot_addr` (a slot below n1 = base + s·stride, a lent one ≥ n1 through the layer's lend table), `LendGate`/`lend_off_reason` (the on/off decision and its refusal reasons), `lend_carve_stage` (when a prompt carve keeps the staging slots), the records' arithmetic (`lend_rec_off`/`lend_n_records`/`lend_kept`); the host test; the `hy4_lend_test` ctest entry |
| f15b5bcf5 (step 2) | src/hy4/hy4_kernels.cu, src/hy4/hy4_kernels.cuh | `group_experts`/`plan_experts` take the lend table (appended, defaulted null — the same pointers as before): `group_lend_kernel`/`plan_lend_kernel` give a lent slot's group/plan entry its blob's address from the table after the unchanged v1.1.86 kernel; the GPU fetch's `eptr` wins over the table |
| 55438960a (step 3) | src/hy4/hy4_model.cu | the model side (+920/−58): the Layer's lend fields, the Gpu's `cT`/`full_b`/`D_W`/`stage_b`, `scratch()` split into `carve()` + `scratch()` (the load's carve the same buffers at the same addresses as before), the whole HY4_LEND block (LendGpu, lend_init/gate, the decode carve, lend_suspend/lend_resume around a prompt, the refill's copier threads through shares of h_stage, lend_publish/lend_idle before HY4_HOT, LendHold, the fault injection and lend_off_if_bad, lend_stop), and the wiring: vis_encode (a picture's room), the moe call sites (the layer's lend table), ps_verify, hot_rebalance (a lent expert counts as one in VRAM), experts_sets (a lent slot on the prompt path refused), the route's timed turns, mtp_rows()/mtp_catch_up/draft's chunks, Model::load (lend_init after the warm-up and the measuring), slot_save/slot_load (the copiers held), Model::forward (lend_enter/lend_leave), Model::idle (lend_idle, lend_unpause) |
| 08552a35e (step 4) | tests/hy4_kernels_test.cu, CMakeLists.txt | the lent-slot cases: group_experts/plan_experts with a table against a host walk through all three group kernels, `lend == nullptr` byte-for-byte as before, eptr/who/no-slot-map cases, the boundary pair, 64-bit offsets; `hy4_kernels_test lend` and the ctest entries `hy4_kernels_test_lend_par` (SAGUARO_HY4_GROUP_PAR2=0) / `hy4_kernels_test_lend_serial` (SAGUARO_HY4_GROUP_SERIAL=1) |
| 7eeff1134 (step 5) | docs/SETTINGS.md | the seven rows: SAGUARO_HY4_LEND (+ _MTP, _NOSTAGE, _THREADS, _ASYNC, _LOG) and the test knob SAGUARO_HY4_LEND_FAULT |

**Fidelity proof.** For every file, the committed diff's +/- lines were compared line for line against the PR's diff
(scratch/up-*-norm.txt vs scratch/our-*-lines.txt): hy4_kernels.cu/.cuh and tests/hy4_kernels_test.cu are identical
modulo the disclosed renames; hy4_model.cu differs in exactly one line beyond them — the load's tail names our
pre-existing `SAGUARO_HY4_NO_WARMUP` (upstream: `HY4_NO_WARMUP`), which the rename layer already made ours. The whole
branch's stat (8 files, +1969/−64) matches the PR's (8 files, +1968/−64) up to the header-comment line count.

**Adaptations to this tree, disclosed (all mechanical, none behavioural):**
- the settings are ours: `HY4_LEND*` → `SAGUARO_HY4_LEND*`, `MAYA_HY4_LEND_FAULT` → `SAGUARO_HY4_LEND_FAULT` (the
  engine reads only SAGUARO_HY4_* since 1.3.x, e0965aea1; the config's bare names are rewritten at start by the
  generic rule, saguaro.py:5220 — nothing to add there);
- the engine's stderr prefix: `"maya-hy4: HY4_LEND:"` → `"saguaro hy4: HY4_LEND:"`;
- the docs rows name the settings as ours and say `SAGUARO_HY4_HOT`/`_FETCH`/`_KV_GROW`/`_PSTREAM`/`_PP` in their text;
- the kernel test's env reads and the two ctest ENVIRONMENT properties use `SAGUARO_HY4_GROUP_*`;
- the INFO/off-reason texts keep upstream's bare switch names (`HY4_LEND unset`, `HY4_KV_GROW (...)`) — the hy4
  engine's existing convention in its messages (HY4_HOT/HY4_PSTREAM/HY4_KV_GROW lines), pinned by hy4_lend_test's
  exact-text checks;
- our forward's PF1 line (`Impl::fwd_chunk`) stays; the lend hooks sit where the PR puts them around it.

**Not ported (deliberate):** nothing from the PR was dropped. The PR touches no serve/, no config and no other
engine; `serve/qfn_engine.py` is untouched (no generator owed). The earlier lend family (#1311/#1317) is superseded
upstream and untouched here.

## 2. Tests run (CPU only, one at a time, nice -n 19, no GPU) and their results

| What | Result |
|---|---|
| `hy4_lend_test` — direct build (`g++ -std=c++17 -O2 -Wall -Wextra`, scratch/port-hy4-lend/) | **PASS**: slot_addr ok, lend_off_reason ok, lend_carve_stage ok, lend_kept 4106615 records checked over 8000 seeded rooms, `hy4_lend_test: ok`, rc=0 |
| `hy4_lend_test` — through the repo's CMake (new dir scratch/port-hy4-lend/build-cfg, `-DMAYA_BUILD_TESTS=ON`, CUDA/HIP off) | configure OK (the CMakeLists edits parse); target builds; binary **PASS** (same output); `ctest -N -R hy4_lend` lists it (Test #36) |
| `tools/test_settings_doc.py` | **5 OK** (the seven added rows break nothing) |
| `tools/saguaro/rename_upstream.py --check` | **CHECK OK** (run after step 5 and again at the end: the tree carries no un-renamed upstream names) |
| `bash -n scratch/port-hy4-lend/run.sh` + the card-free paths | syntax OK; `CLASS=p40` prints N/A and exits 0; a missing EXE / missing PACK refuse politely (rc=1) |

No GPU was run and none can be: this box has no nvcc/hipcc in PATH, so the CUDA/HIP build and every GPU test are the
manager's (below). One disclosure: testing the script's `CLASS=auto` detection here made it run
`nvidia-smi --query-gpu=compute_cap` once (a read-only query, no load; the box answered and the script classified
t4, then stopped at the missing EXE). Nothing else outside the worktree was read, listed or written.

## 3. The manager's card batch (GPU — nothing of this ran here)

Card script: **`scratch/port-hy4-lend/run.sh`** (uncommitted, scratch/ is gitignored; bash -n clean; every write
under `scratch/port-hy4-lend/out-<class>/`). Usage in the header; the knobs: `CLASS` (t4 | gfx1201 | auto), `EXE`,
`PACK`, `IDS`, `SEQ` (default `short:160,10k:160`), `T4TP=4` (the fleet's TP shape), `CLOCK=1`, `KL=1`,
`LEND_MTP=1`, `LEND_LOG` (default 1). Per class it prints: the `INFO lend:` decision line (lends <x> GB (<k> experts)
or the off reason), the decode tok/s off vs on and their ratio, and the exactness — the tokens' md5s off vs on
(bit-identical when equal; when they differ, both arms' first tokens and the KL owed: `KL=1` runs bench/hy4/kld_seed.py's
seed + the engine's `--kld`/`--kld-save` pair, which prints the running KL and the top-1 agreement). The cards are
claimed by bench/hy4/run.py itself.

**Host classes (the 12-07 rule):**
- **T4 sm_75 (CUDA) — APPLIES.** Two shapes: the default non-TP shape (lending's shape — the layer split) and
  `T4TP=4` (the fleet's config: expect `INFO lend: off (tensor parallel)` and on == off, bit-identical trivially).
- **RX 9070 XT gfx1201 (HIP) — APPLIES.** Hy4 builds and runs there (docs/AMD_SAGUARO.md), one card, the experts
  mostly on the CPU lane; `EXE` must be the HIP build.
- **P40 sm_61 — N/A.** Hy4 is tensor-core only, no Pascal kernels (docs/HY4-FLASH.md); the script refuses politely.
- **Mac Metal — N/A.** Hy4 is not built on Mac.

Build/test list (the intake gate, docs/UPSTREAM.md §6):
1. Full CUDA (sm_75) + HIP (gfx1201) build of all engines — the changed TUs are src/hy4/hy4_model.cu and
   src/hy4/hy4_kernels.cu; the signature change is defaulted, so src/ling/ling_model.cu and tests/hy4_experts_test.cu
   (the other callers) must compile unchanged.
2. `ctest -R hy4` on the card build: hy4_lend_test (CPU), hy4_kernels_test, **hy4_kernels_test_lend_par**,
   **hy4_kernels_test_lend_serial** (the three new GPU entries), plus hy4_plan_test / hy4_experts_test / hy4_vision_test
   as the build's pass set.
3. The A/B: `CLASS=t4 ./scratch/port-hy4-lend/run.sh` and `CLASS=gfx1201 EXE=<hip build> ...`, then `CLASS=t4 T4TP=4`
   for the fleet-shape refusal; grade POS/NEU/NEG from the printed speed ratio + exactness.
4. The fault injection (GPU): one run each with `SAGUARO_HY4_LEND_FAULT=once` and `=always` (and `SAGUARO_HY4_LEND_ASYNC=0`
   + `once` — it never fires there, per the docs row): lending turns itself off with one stderr line and the run
   finishes (`lend_off_if_bad`'s reset path).
5. The plan's interaction note: our Hy4 configs' `--chunk` sizing — a smaller chunk decoded faster precisely because
   less VRAM was held for prompts; with lending the pressure is gone. Measure decode tok/s at `--chunk 2048` on vs
   off, and whether a different chunk (larger — more prompt room per read — or smaller) now wins on the T4 shape.
6. Where upstream says "same tokens" it does not — this one changes residency: if the md5s differ, the KL gate
   (docs/UPSTREAM.md §6: KL vs the previous release on our T4s, opt-in if it fails the bar) decides whether it ever
   goes on by default.

## 4. License / credit

Upstream main tree (src/, docs/) is MIT; the PR is an upstream contribution by Drew (all 8 commits), covered by the
tree-wide NOTICE.md credit ("Project Maya (Peasant Smith and the Project Maya contributors) ... apply to this code") —
no NOTICE change owed, the commits cite "(upstream <hash>, ported)" per the house procedure for unmerged PRs. The PR
is still open upstream (fetched as local branch `pr/hy4-lend-1432`, head 0b34fd269, kept in .git for re-diffing).

## 5. Open questions

1. **Where does Hy4 run non-TP in our fleet?** The port's value rides on it: the 9070 XT row is single-card (yes),
   the 4x T4 fleet is `--tp 4` (no — the gate refuses). If the manager wants lending on the T4 boxes, the question is
   whether a non-TP layer split is acceptable there at all (the docs' 32 tok/s row is the TP one) — a deployment
   question, not a code one.
2. **The PR is open upstream.** If #1432 changes before a merge (reviewers on mw00/project-maya), re-diff against
   `pr/hy4-lend-1432` and re-port the deltas; the port cites head 0b34fd269.
3. **MTP/drafting interaction.** The fleet config carries `SAGUARO_HY4_DRAFT_FILE` — if a start loads the MTP block,
   lending refuses unless `SAGUARO_HY4_LEND_MTP=1` (its passes then go in chunks of the head GPU's decode carve —
   `mtp_rows()`). The card script has `LEND_MTP=1` for that arm; which arm the fleet would run is the manager's call.
4. **HY4_PP + lending on our tree.** Upstream's docs row says lending works beside HY4_PP, and our forward wires
   lend_enter/lend_leave around the `pp_go` path exactly where the PR does — but our PF1 chunking (`fwd_chunk`) is
   ours; a PP + lending run on the T4 boxes is worth one look in the same batch (the card script's ENGINE_ARGS takes
   `--` args if the manager wants it).
5. **85%-in-VRAM TP rows and the gate's `every expert in VRAM` refusal.** On the fleet's TP config lending refuses
   on two counts (tp, and near-all-in-VRAM); nothing to fix — upstream's design — but the grading batch should not
   read the refusal as a port failure.

## 6. Housekeeping

- 5 named-path commits (a4b63a9fe, f15b5bcf5, 55438960a, 08552a35e, 7eeff1134) + this report's commit; no
  attribution trailers; the worktree is clean; PLAN-port-hy4-lend.md left uncommitted per the plan's rule.
- This REPORT is committed with -f past the shared info/exclude that names REPORT-*.md, the house way, per the run's
  operator instruction (the plan's "never commit REPORT/PLAN files" line yields to it — the precedence 4bc50970d and
  siblings recorded).
- Scratch evidence (uncommitted, scratch/ is gitignored): scratch/REPORT-up-maya-1207.md (the cited report, recovered
  from git history 0b342dd8e — the /data/llm/saguaro-q1-up-maya-1207 clone is outside the worktree and was not read),
  scratch/pr-model.diff / pr-kernels.diff / pr-tests.diff (the PR's diffs), scratch/up-final-*.cu / up-lend-block.txt /
  up-carve.txt / lend-block-renamed.txt / doc-rows.txt (the port's reference material), scratch/our-*-lines.txt /
  up-*-norm.txt (the fidelity comparisons), scratch/port-hy4-lend/{hy4_lend_test, build-cfg/, run.sh, out-*/ when the
  manager runs it}.
- Local branch `pr/hy4-lend-1432` (the fetched PR head) kept for re-diffing; no remote was modified.
- No GPU run, no engine run, no nvidia-smi load (the one compute_cap query is disclosed in §2); nothing outside the
  worktree read, listed or written; relative paths only; no sub-agents; scratch/ only for temp files.