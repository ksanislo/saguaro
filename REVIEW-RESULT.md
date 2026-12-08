# REVIEW-RESULT-port-hy4-lend

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (6 commits: the five named-path port commits a4b63a9fe / f15b5bcf5 / 55438960a / 08552a35e / 7eeff1134 plus the force-added REPORT 6a154e38a; 9 files, code +1969/-64 plus the report's 157) against PLAN-port-hy4-lend.md and REPORT-port-hy4-lend.md. The port of upstream PR #1432 (HY4_LEND, the idle prompt arena lent to routed experts between prompts) is faithful — re-verified independently line for line against the PR branch fetched into this worktree — and the feature-OFF (default) behaviour is unchanged hunk by hunk. No correctness bug on any default-reachable path; the findings are two nits (both upstream's own lines, neither actionable in this tree) and four observations. The report's conditional question was answered first and its fleet-shape correction is verified (below).

## Fidelity — re-verified independently

- The PR diffs in scratch/ were re-generated from the worktree's own `pr/hy4-lend-1432` branch (head 0b34fd269e5..., matching the report; the head is not an ancestor of HEAD — the PR is open, kept for re-diffing) and match them exactly (model and tests diffs identical line sets).
- Applying the disclosed mechanical renames — the bare HY4_LEND* names to SAGUARO_HY4_LEND* per the 1.3.x read-only-SAGUARO rule (e0965aea1; configs' bare names are rewritten at start by the pre-existing generic rule, saguaro.py:5220 BARE_ENGINE_ENV, so nothing was owed in saguaro.py), the 'saguaro hy4:' stderr prefix, the 'saguaro-hy4's' comment prefix (the file's existing convention), the docs rows' setting names, SAGUARO_HY4_GROUP_* in the test and the two ctest ENVIRONMENT properties, and our pre-existing SAGUARO_HY4_NO_WARMUP line — the committed +/- lines compare to the PR's as:
  - src/hy4/hy4_model.cu: 978 lines, 0 diff blocks;
  - src/hy4/hy4_kernels.cu / .cuh: 40 lines, 0 blocks;
  - src/hy4/hy4_lend.hpp: 83 lines, 0 blocks;
  - tests/hy4_kernels_test.cu: identical modulo two comment renames;
  - tests/hy4_lend_test.cpp: identical modulo two comment renames, one of them a wrapped comment line — the +1969 vs the PR's +1968 exactly;
  - CMakeLists.txt: identical modulo the comment prefix.
- The cited survey report is in the git history (0b342dd8e) and the scratch copy matches the git object byte-for-byte; its #1432 row (top-10 item 3, plain PORT, +34/63% on sm_75, 13%-in-VRAM shape, "4x T4 Hy4 = the same shape") is quoted accurately.
- The report's §0 correction is verified and matters for grading: configs/Hy4-Flash-Maya-S-IQ2_S.json carries "--tp", "4", and the gate refuses tensor parallel (src/hy4/hy4_lend.hpp:51) — on the fleet's config the switch is inert (it refuses itself; on == off trivially, which the card script's T4TP=4 arm proves on the card). Lending's shapes here are the non-TP Hy4 (the single RX 9070 XT, a 4x T4 layer split). The grading batch should not read the TP refusal as a port failure — the report says so.

## Feature-OFF behaviour unchanged (byte-identical paths) — checked hunk by hunk

- lend_init returns at once when SAGUARO_HY4_LEND is unset or 0 (src/hy4/hy4_model.cu:8677-8678): no INFO line, no allocation, no stream/event/thread; ~Impl's lend_stop is then a no-op (LG empty, no threads).
- scratch()'s split into carve(): on the OFF path it runs exactly twice with identical arguments (T = Tc, stage_b, assign false then true). The new A computation equals the old ta() (hy4_model.cu:2222); the positions keep Tp = Tc rows in every carve; sS_n / lo / nk are set in the same assign pass as the base set them; the new `if (A >= T) gp.wcache = nullptr` is a no-op on the first assign pass (wcache starts null and the base never assigned it when A >= T — the line exists for lending's later carves only).
- group_experts / plan_experts: the appended defaulted `lend = nullptr, n1 = 0` (src/hy4/hy4_kernels.cuh:181/:186) — with a null table nothing more is launched (src/hy4/hy4_kernels.cu:3693-3695, :3702); the v1.1.86 kernel bodies are untouched; the other callers (src/ling/ling_model.cu:3413/:3437/:3478/:5790/:5811/:5849, tests/hy4_experts_test.cu) compile unchanged (defaulted appends).
- routed_token hands the kernels the lend table only when `slot == l.slot_d && l.n_lend > 0` (hy4_model.cu:6929) — n_lend is 0 when OFF.
- experts_sets' refusal is gated on n_lend > 0 (:9357); hot_rebalance's partition degenerates to the base's when OFF (lend_busy empty, slots always < n_res: :8455-8456); ps_verify's check is equivalent when OFF (:7694); mtp_rows() returns Tc when OFF (cT == Tc: :10224-10227), so the MTP/draft chunking `a += C` is the base's `a += Tc` exactly.
- The route-timing check (:9847 — upstream's own line, pr-model.diff:1067) is inert when OFF: the branch requires lane_on = l.partial() (:9722), and a partial layer's GPU always carries staging slots (scratch's stage_b = blob * stage_slots() at :5605, the allocations at :5738-5752, stage_slots() >= kStage = 128 > 0 at :2240/:2244), so gp.stage != nullptr wherever the branch can run. (Were it reachable, the streamed flag, the hot_count call and the zero-add bookkeeping would differ — verified unreachable on the OFF path.)
- slot_save / slot_load's LendHold (:13036/:13185), forward's lend_enter / lend_leave (:13870/:13901), idle's lend_idle / lend_unpause (:13918/:13921) and vis_encode's lend block (:5085-5089) are all no-ops when OFF (lend_on false / no threads).
- The load order inserts lend_init between measure_pc and snap_setup (:12961; the NO_WARMUP path :12908) — an immediate true when OFF, so the sequence is unchanged.

## Locks, threads, stdout interleaving

- lend_mu (a non-reentrant std::mutex): no nested acquire anywhere — lend_pause / lend_unpause / lend_worker / lend_off_if_bad / lend_stop each take it only when not already held, and lend_off_if_bad (:9268) / lend_stop (:9322) release it (scoped lock_guard) before joining the copiers, so the waiting workers can re-acquire and see lend_quit.
- The refill queue's invariant holds: q / qn / ist change only while the copiers are held (the LendHold scopes in lend_enter :9198 / lend_leave :9221 / lend_picture :9232 / lend_idle / slot_save / slot_load; lend_plan runs only from lend_resume under a hold), and copiers take items only by the grab CAS below qn and only when not held.
- No live record is ever overwritten: copiers fill only rec_st == 1 records (not in any slot map until published); publish (lend_idle between requests, before HY4_HOT moves; or a resume fill) uploads the lend table then the slot map on the GPU's stream and synchronises (lend_publish, :9019 ff.), and its `slot_of >= 0 -> skip` guard keeps an expert hot_rebalance took in the meantime from being held twice.
- h_stage sharing (the lend rings are shares of it, :8741): every other user runs with the copiers held or is refused by the gate — the prompt bounce (experts_streamed / streamed_pipe, prompt path, held by lend_enter), hot_rebalance's gather (idle, held until after its move, :13918-13921), KV_GROW's grow_set (refused by the gate, hy4_lend.hpp:53); q4x never touches h_stage; HY4_PP's stage 1 has its own (:11408).
- group_lend_kernel's <<<1, 256>>> is sufficient: every routed_token call site is guarded by T <= W = 16 (src/hy4/hy4_kernels.cuh:13; hy4_model.cu:9773/:9858-9863/:12178) and n_used <= 16, so the token path has at most 256 entries and groups; the prompt path never sees the lend table (lend_suspend takes every lent slot out of the maps first, and experts_sets refuses any that remain).
- stdout/stderr: the INFO lines go through the info vector (load thread only); the runtime lines are single fprintf calls — the copiers' failure line is once per process (a static atomic `said`), the publish report is per-GPU guarded (lg.reported) — no line tearing.
- The copiers' double-buffered ring blobs: finish() synchronises the copy's event before the blob is reused, and each copier's two blobs stay within its GPU's per-blob share (lend_threads <= per / 2, :8735).

## Generated files, outside paths, secrets

- serve/qfn_engine.py and engines/ are untouched — the diff touches only the eight expected files plus the REPORT; no regeneration is owed (the switch is read in the engine source; the configs' bare names are the generic rule's, saguaro.py:5220).
- No absolute path and no secret on any + line (the only grep hits are the docs rows' "token window" prose).
- The card script (uncommitted, scratch/port-hy4-lend/run.sh, scratch/ is gitignored): every write under scratch/port-hy4-lend/out-*, the only nvidia-smi use a read-only compute_cap query for CLASS=auto, the repo's own bench/hy4 tooling for the runs; bash -n clean (re-checked here).

## Tests that really exercise the change

- hy4_lend_test (CPU): rebuilt here from HEAD with g++ -std=c++17 -O2 -Wall -Wextra — zero warnings, PASS (slot_addr, lend_off_reason, lend_carve_stage, and 4106615 records over 8000 seeded rooms — the count matches the report exactly); also PASS through the repo's CMake in a fresh dir (configure OK with MAYA_BUILD_TESTS=ON and CUDA/HIP off, Test #36, ctest 1/1). The gate's exact reason texts, the full 8-reason precedence matrix, the carve rule over a grid and the environment's purity are pinned there.
- hy4_kernels_test's lent cases (GPU — the manager's): the table against a host walk through all three group kernels (the default entry plus hy4_kernels_test_lend_par / _serial, CMakeLists.txt:1312-1316), lend == nullptr byte-for-byte the call without the arguments, eptr over the table, who's entries left out, no slot map, the boundary pair (slots n1 - 1 and n1), 64-bit offsets, and the largest window's 256-entry case (tests/hy4_kernels_test.cu:1467-1499).
- tools/test_settings_doc.py: re-run here, 5 OK. tools/saguaro/rename_upstream.py --check: CHECK OK (no un-renamed upstream names in the tree).
- Gap, accepted and disclosed: the +920 lines of model-side machinery (suspend/resume, the copiers, publish, the fault injection, the reset paths) have no CPU-runnable test — the manager's GPU batch below is the real gate, and the report lists it.

## Findings

### FIX-FIRST

None.

### LOW

None.

### NITS

1. **The lend ring's sizing overflows h_stage with more than 64 lending GPUs (upstream's line, unreachable here).** src/hy4/hy4_model.cu:8734 `per = std::max(2, std::min(64, kStage / (int) gis.size()) & ~1)` with kStage = 128 (:2240): for gis.size() in [65, 127] the division gives 1, `& ~1` rounds it to 0, max(2, 0) = 2, and gis.size() * per reaches 130..254 blobs while sh[0].h_stage is allocated blob * kStage (:5735) — the copiers' rings would write past the pinned allocation. Unreachable on every host class this change touches (the fleet is at most 4 GPUs, and a lending GPU needs partial layers plus room plus blob <= stage_blob), and it is upstream PR #1432's own line — the port is verbatim per the plan's "port EXACTLY", so fixing it here would break the fidelity proof. An upstream-side follow-up if anything; noted so the next reader does not mistake it for the port's invention.
2. **HY4_PP + lending: lend_inline's `lane->parallel_for` takes no pp_lane_mu (upstream's line).** src/hy4/hy4_model.cu:8935 vs the prompt path's lane users, which take it when pp_live (:9537-9538, :9878-9879). lend_inline runs between requests ("the lane is idle then" — its own comment) and the first fill runs before pp_init (load order :12961), but with HY4_PP live another stage could be on the lane's pool when a request-end refill runs. The report's open question 4 already flags PP + lending as "worth one look in the same batch" — the manager's batch should include one PP + lending run on the T4 boxes (the card script's ENGINE_ARGS takes `--` args).

### Observations (verified, no action)

1. The report's §0 correction (above) is accurate: configs/Hy4-Flash-Maya-S-IQ2_S.json "--tp", "4"; the gate's tp > 1 refusal at hy4_lend.hpp:51; docs/HY4-FLASH.md's Speed table holding 85% of the experts in VRAM for that row. The switch's value on the fleet rides on the non-TP deployment question (the report's open question 1), not on this code.
2. n_lane() counts lent experts as "not in VRAM" (slot_of.size() - n_res is a constant, hy4_model.cu:526-528), but its callers all run before lend_init (ps_init :7713/:7726 via :5848, lane_bytes :5815 — lend_init is at :12961), so there is no interaction; upstream's semantics regardless.
3. The gate's "every expert in VRAM" refusal text also covers the no-CPU-lane case (experts_outside requires lane != nullptr, :8689), but lane == null iff n_partial == 0 iff there is no lend layer, so the text is accurate whenever reached; the tp refusal fires first anyway (hy4_lend.hpp:51 before :55). Cosmetic.
4. The kernel test's default ctest entry runs the lent cases under whichever group kernel the environment picks (par2 by default); the two new entries add group_par_kernel and group_kernel — all three are covered across the entries (tests/hy4_kernels_test.cu:1074-1079 reads the same envs as group_experts, hy4_kernels.cu:3681-3682).

## Tests run here (CPU only, one at a time, nice -n 19, no GPU)

- hy4_lend_test: direct build (g++ -std=c++17 -O2 -Wall -Wextra, zero warnings) and run — PASS, rc 0, 4106615 records; and through the repo's CMake in a fresh dir (scratch/review/build-cfg, -DMAYA_BUILD_TESTS=ON, CUDA/HIP off): configure OK, target builds, ctest -R hy4_lend_test 1/1 Passed (Test #36).
- tools/test_settings_doc.py — 5 OK. tools/saguaro/rename_upstream.py --check — CHECK OK.
- bash -n scratch/port-hy4-lend/run.sh — clean.
- No GPU was used and none can be: no nvcc/hipcc in PATH, no CUDA/HIP binary run, no engine run, no nvidia-smi (not even a query — the coder's one disclosed compute_cap query was not repeated here). Every write landed under scratch/ (gitignored).

## GPU tests left to the manager (none run here — listed per the run rules)

Per REPORT §3, verified consistent with the diff:
1. Full CUDA (sm_75) + HIP (gfx1201) builds of all engines — the changed TUs are src/hy4/hy4_model.cu and src/hy4/hy4_kernels.cu; the defaulted appends must leave src/ling/ling_model.cu and tests/hy4_experts_test.cu compiling unchanged.
2. ctest -R hy4 on the card build: hy4_lend_test (CPU), hy4_kernels_test, hy4_kernels_test_lend_par, hy4_kernels_test_lend_serial, plus the pass set (hy4_plan_test / hy4_experts_test / hy4_vision_test).
3. The per-class A/B: CLASS=t4 (the default non-TP shape), CLASS=t4 T4TP=4 (the fleet's refusal and on == off), CLASS=gfx1201 EXE=<hip build> — the INFO lend: decision line, the decode tok/s off vs on and their ratio, the md5 exactness, and KL=1's --kld pair; grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md. Host classes: T4 sm_75 applies (two shapes), RX 9070 XT gfx1201 applies (HIP build), P40 sm_61 N/A (Hy4 is tensor-core only), Mac Metal N/A (not built).
4. The fault injection: SAGUARO_HY4_LEND_FAULT=once and =always (and ASYNC=0 + once — it never fires there, per the docs row): lending turns itself off with one stderr line and the run finishes (lend_off_if_bad's reset path).
5. The --chunk sizing interaction the survey's item 3 flags: decode tok/s at --chunk 2048 on vs off, and whether a different chunk now wins on the T4 shape.
6. The KL gate (docs/UPSTREAM.md §6) if the md5s differ — residency changes can move the answers' last bits (the docs row says so), so the switch stays opt-in until the cards grade it.
Plus, from this review: one HY4_PP + lending run on the T4 boxes (nit 2 / open question 4), and the MTP arm (LEND_MTP=1) if the fleet loads the MTP block (open question 3).

## Commit hygiene

- The five named-path commits touch only their declared files (verified per commit); the REPORT is force-added past the shared exclude per the house way; PLAN-port-hy4-lend.md is uncommitted per the plan's rule; no Co-Authored-By / Claude-Session / Assisted-by trailers (checked empty across the range); the upstream hashes are cited per the house procedure for unmerged PRs, and the tree-wide NOTICE.md credit covers Drew's contribution (upstream MIT).
- `pr/hy4-lend-1432` is kept at 0b34fd269 for re-diffing; the PR is open — if it moves before a merge, re-port the deltas (the report's open question 2).
- Reviewer run: read-only in-worktree, relative paths only, no cd, no git stash, no pkill -f / pgrep -f, no sub-agents; one disclosed metadata read — git check-ignore printed the shared gitdir's info/exclude path/lines (git's own gitdir resolution, the sibling reviews' disclosure pattern); scratch artefacts under scratch/review/ and scratch/port-hy4-lend/ only (gitignored); REVIEW-RESULT.md committed named-path with -f past the shared exclude that names it (:42, the house way per e28549027 / 1e4186246 / ffd99eaf7 / a8cd64ec0 / fdef37424), nothing else edited or committed; no attribution lines.